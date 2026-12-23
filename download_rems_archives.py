#!/usr/bin/env python3
"""Download MSL REMS calibrated .TAB files (Sols 3903-4967) into 11 .tar.xz archives."""

import argparse
import csv
import ftplib
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

FTP_HOST = "atmos.nmsu.edu"
DEFAULT_MANIFEST = Path("/home/soumye/REMS_Mars_Project/rems_sol_3903_4967_manifest.csv")
DEFAULT_ARCHIVES_DIR = Path("/home/soumye/REMS_Mars_Project/archives")
DEFAULT_STAGING_DIR = Path("/home/soumye/REMS_Mars_Project/staging_rems")

SOL_PARTS = [
    (1, 3903, 3999),
    (2, 4000, 4099),
    (3, 4100, 4199),
    (4, 4200, 4299),
    (5, 4300, 4399),
    (6, 4400, 4499),
    (7, 4500, 4599),
    (8, 4600, 4699),
    (9, 4700, 4799),
    (10, 4800, 4899),
    (11, 4900, 4967),
]

MIN_STREAM_BPS = 25_000
STALL_WINDOW_SEC = 20.0


def load_manifest(manifest_path: Path, product_types: set[str]) -> list[dict]:
    """Load manifest rows filtered to requested product types (e.g. RMD)."""
    rows = []
    with manifest_path.open("r", newline="") as f:
        for row in csv.DictReader(f):
            fname = row["filename"]
            ptype = fname[13:16].upper()
            if ptype in product_types:
                row["sol"] = int(row["sol"])
                row["size_bytes"] = int(row["size_bytes"])
                rows.append(row)
    rows.sort(key=lambda r: (r["sol"], r["filename"]))
    return rows


def verify_tar_xz(archive_path: Path, expected_count: int) -> bool:
    """Verify .tar.xz integrity and exact member file count."""
    if not archive_path.exists() or archive_path.stat().st_size == 0:
        return False
    res = subprocess.run(
        ["tar", "-tJf", str(archive_path)],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return False
    members = [line for line in res.stdout.splitlines() if line.upper().endswith(".TAB")]
    return len(members) == expected_count


def connect_ftp(timeout: int = 35) -> ftplib.FTP:
    """Open an anonymous FTP connection to atmos.nmsu.edu."""
    ftp = ftplib.FTP(FTP_HOST, timeout=timeout)
    ftp.login()
    return ftp


def download_file_resumable(
    ftp: ftplib.FTP,
    ftp_path: str,
    part_file: Path,
    expected_size: int,
    on_bytes,
) -> None:
    """Download a file with FTP REST resume and a slow-stream stall watchdog."""
    offset = 0
    if part_file.exists():
        cur_size = part_file.stat().st_size
        if cur_size == expected_size:
            return
        if 0 < cur_size < expected_size:
            offset = cur_size
        else:
            part_file.unlink()

    mode = "ab" if offset > 0 else "wb"
    window_start = time.time()
    window_bytes = 0

    with part_file.open(mode) as fh:
        def cb(chunk: bytes) -> None:
            nonlocal window_start, window_bytes
            fh.write(chunk)
            n = len(chunk)
            window_bytes += n
            on_bytes(n)
            now = time.time()
            elapsed = now - window_start
            if elapsed >= STALL_WINDOW_SEC:
                rate = window_bytes / elapsed
                if rate < MIN_STREAM_BPS:
                    raise TimeoutError(
                        f"Slow stream ({rate / 1024:.1f} KB/s < {MIN_STREAM_BPS / 1024:.0f} KB/s), reconnecting"
                    )
                window_start = now
                window_bytes = 0

        ftp.retrbinary(
            f"RETR {ftp_path}",
            cb,
            blocksize=65536,
            rest=offset if offset > 0 else None,
        )


def create_tar_xz(staging_dir: Path, archive_path: Path, expected_count: int, part_label: str) -> None:
    """Compress staged SOL directories into a verified .tar.xz archive."""
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_archive = archive_path.with_suffix(".xz.tmp")
    if tmp_archive.exists():
        tmp_archive.unlink()

    sol_dirs = sorted(p.name for p in staging_dir.iterdir() if p.is_dir())
    print(f"[{part_label}] Compressing {expected_count} files into {archive_path.name}...", flush=True)
    t0 = time.time()

    tar_proc = subprocess.Popen(
        ["tar", "-C", str(staging_dir), "-cf", "-", *sol_dirs],
        stdout=subprocess.PIPE,
    )
    with tmp_archive.open("wb") as out_f:
        xz_proc = subprocess.Popen(
            ["xz", "-T0", "-6", "-c"],
            stdin=tar_proc.stdout,
            stdout=out_f,
        )
        assert tar_proc.stdout is not None
        tar_proc.stdout.close()
        xz_rc = xz_proc.wait()
        tar_rc = tar_proc.wait()

    if tar_rc != 0 or xz_rc != 0:
        raise RuntimeError(f"[{part_label}] Compression failed (tar={tar_rc}, xz={xz_rc})")

    if not verify_tar_xz(tmp_archive, expected_count):
        raise RuntimeError(f"[{part_label}] Verification failed for {tmp_archive}")

    tmp_archive.replace(archive_path)
    dt = time.time() - t0
    print(
        f"[{part_label}] Created & verified {archive_path.name} "
        f"({archive_path.stat().st_size / 1e6:.2f} MB) in {dt:.1f}s",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Download MSL REMS .TAB dataset in 11 .tar.xz archives.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--archives-dir", type=Path, default=DEFAULT_ARCHIVES_DIR)
    parser.add_argument("--staging-dir", type=Path, default=DEFAULT_STAGING_DIR)
    parser.add_argument("--types", default="RMD", help="Comma-separated product types (e.g. RMD or ADR,RMD,RNV,RTL)")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent FTP workers (recommended 4-6)")
    parser.add_argument("--max-staged-parts", type=int, default=2, help="Max concurrent parts staged on disk")
    args = parser.parse_args()

    product_types = {t.strip().upper() for t in args.types.split(",") if t.strip()}
    rows = load_manifest(args.manifest, product_types)
    type_tag = "_".join(sorted(product_types)).lower()
    total_raw = sum(r["size_bytes"] for r in rows)
    print(
        f"Loaded {len(rows)} files ({total_raw / 1e9:.2f} GB raw) for types={sorted(product_types)}",
        flush=True,
    )

    t_all = time.time()
    pending_parts = []
    done_files = 0
    done_bytes = 0

    for part_num, sol_start, sol_end in SOL_PARTS:
        part_items = [r for r in rows if sol_start <= r["sol"] <= sol_end]
        part_label = f"part{part_num:02d} sol{sol_start}-{sol_end}"
        archive_name = f"rems_{type_tag}_part{part_num:02d}_sol{sol_start}_{sol_end}.tar.xz"
        archive_path = args.archives_dir / archive_name

        if verify_tar_xz(archive_path, len(part_items)):
            print(
                f"[{part_label}] Already complete & verified: {archive_name} "
                f"({archive_path.stat().st_size / 1e6:.2f} MB)",
                flush=True,
            )
            done_files += len(part_items)
            done_bytes += sum(i["size_bytes"] for i in part_items)
            continue

        part_staging = args.staging_dir / f"part{part_num:02d}"
        part_staging.mkdir(parents=True, exist_ok=True)
        todo = []
        for item in part_items:
            dest = part_staging / item["sol_dir"] / item["filename"]
            if dest.exists() and dest.stat().st_size == item["size_bytes"]:
                done_files += 1
                done_bytes += item["size_bytes"]
            else:
                part_file = dest.with_suffix(dest.suffix + ".part")
                if part_file.exists() and part_file.stat().st_size < item["size_bytes"]:
                    done_bytes += part_file.stat().st_size
                todo.append(item)

        pending_parts.append({
            "num": part_num,
            "label": part_label,
            "staging": part_staging,
            "archive": archive_path,
            "expected_count": len(part_items),
            "todo": todo,
            "remaining": len(todo),
        })

    if not pending_parts:
        print("All 11 archives are already complete and verified.", flush=True)
        return 0

    task_q: queue.Queue = queue.Queue()
    compress_q: queue.Queue = queue.Queue()
    part_slots = threading.Semaphore(args.max_staged_parts)
    lock = threading.Lock()
    state = {
        "files": done_files,
        "bytes": done_bytes,
        "start_bytes": done_bytes,
        "last_log": time.time(),
        "errors": [],
    }

    def add_bytes(n: int) -> None:
        with lock:
            state["bytes"] += n
            now = time.time()
            if now - state["last_log"] >= 15.0:
                dt = max(now - t_all, 0.01)
                speed = (state["bytes"] - state["start_bytes"]) / dt / 1e6
                pct = state["bytes"] / total_raw * 100.0
                rem_mb = max(total_raw - state["bytes"], 0) / 1e6
                eta_min = (rem_mb / speed / 60.0) if speed > 0.05 else float("inf")
                print(
                    f"[overall] {state['files']}/{len(rows)} files | "
                    f"{state['bytes']/1e9:.2f}/{total_raw/1e9:.2f} GB ({pct:.1f}%) "
                    f"@ {speed:.2f} MB/s | ETA ~{eta_min:.0f} min",
                    flush=True,
                )
                state["last_log"] = now

    def download_worker(wid: int) -> None:
        ftp = None
        while True:
            entry = task_q.get()
            if entry is None:
                task_q.task_done()
                break

            part_info, item = entry
            dest = part_info["staging"] / item["sol_dir"] / item["filename"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            part_file = dest.with_suffix(dest.suffix + ".part")
            expected = item["size_bytes"]
            success = False

            for attempt in range(1, 10):
                prev_part_size = part_file.stat().st_size if part_file.exists() else 0
                try:
                    if ftp is None:
                        ftp = connect_ftp()
                    download_file_resumable(ftp, item["ftp_path"], part_file, expected, add_bytes)
                    actual = part_file.stat().st_size
                    if actual != expected:
                        raise IOError(f"Size mismatch for {item['filename']}: {actual} != {expected}")
                    part_file.replace(dest)
                    success = True
                    break
                except Exception as exc:
                    if ftp is not None:
                        try:
                            ftp.close()
                        except Exception:
                            pass
                        ftp = None
                    # Reconcile byte counter if part_file was reset/shrunk
                    cur_part_size = part_file.stat().st_size if part_file.exists() else 0
                    if cur_part_size < prev_part_size:
                        add_bytes(cur_part_size - prev_part_size)
                    if attempt == 9:
                        with lock:
                            state["errors"].append(f"[{part_info['label']}] {item['filename']}: {exc}")
                    else:
                        time.sleep(min(2.0 * attempt, 10.0))

            if success:
                with lock:
                    state["files"] += 1
                    part_info["remaining"] -= 1
                    if part_info["remaining"] == 0:
                        compress_q.put(part_info)

            task_q.task_done()

        if ftp is not None:
            try:
                ftp.quit()
            except Exception:
                try:
                    ftp.close()
                except Exception:
                    pass

    def compress_worker() -> None:
        while True:
            part_info = compress_q.get()
            if part_info is None:
                compress_q.task_done()
                break
            try:
                create_tar_xz(
                    part_info["staging"],
                    part_info["archive"],
                    part_info["expected_count"],
                    part_info["label"],
                )
                shutil.rmtree(part_info["staging"], ignore_errors=True)
            except Exception as exc:
                with lock:
                    state["errors"].append(f"[{part_info['label']}] compress: {exc}")
            finally:
                part_slots.release()
                compress_q.task_done()

    comp_thread = threading.Thread(target=compress_worker, daemon=True)
    comp_thread.start()
    dl_threads = [threading.Thread(target=download_worker, args=(i,), daemon=True) for i in range(args.workers)]
    for t in dl_threads:
        t.start()

    for part_info in pending_parts:
        part_slots.acquire()
        if state["errors"]:
            part_slots.release()
            break
        if not part_info["todo"]:
            print(f"[{part_info['label']}] All {part_info['expected_count']} files already staged.", flush=True)
            compress_q.put(part_info)
        else:
            print(
                f"[{part_info['label']}] Queued {len(part_info['todo'])}/{part_info['expected_count']} files...",
                flush=True,
            )
            for item in part_info["todo"]:
                task_q.put((part_info, item))

    for _ in range(args.workers):
        task_q.put(None)
    for t in dl_threads:
        t.join()

    compress_q.put(None)
    comp_thread.join()

    if state["errors"]:
        raise RuntimeError(f"{len(state['errors'])} failures: {state['errors'][:5]}")

    if args.staging_dir.exists() and not any(args.staging_dir.iterdir()):
        args.staging_dir.rmdir()

    archives = sorted(args.archives_dir.glob(f"rems_{type_tag}_part*.tar.xz"))
    total_comp = sum(a.stat().st_size for a in archives)
    print(
        f"\nALL DONE in {(time.time() - t_all) / 60:.1f} min: "
        f"{len(archives)} archives, {total_comp / 1e6:.2f} MB compressed "
        f"(from {total_raw / 1e9:.2f} GB raw).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
