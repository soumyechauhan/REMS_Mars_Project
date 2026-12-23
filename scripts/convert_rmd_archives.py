import tarfile
import csv
import re
import io
from pathlib import Path, PurePosixPath
from collections import Counter


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path.home() / "REMS_Mars_Project"

ARCHIVE_DIR = BASE_DIR / "archives"

OUTPUT_DIR = BASE_DIR / "converted_csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# STATISTICS
# ============================================================

stats = Counter()

sol_numbers = set()

errors = []


# ============================================================
# CHECK WHETHER A MEMBER IS RMD DATA
# ============================================================

def is_rmd_tab(member_name):

    path = PurePosixPath(member_name)

    filename = path.name.upper()

    # Only .TAB files
    if path.suffix.upper() != ".TAB":
        return False

    # Only files containing RMD in their filename
    if "RMD" not in filename:
        return False

    return True


# ============================================================
# DETECT SOL NUMBER
# ============================================================

def extract_sol(filename):

    match = re.search(
        r"RMD(\d{4,5})",
        filename.upper()
    )

    if match:
        return int(match.group(1))

    return None


# ============================================================
# SAFE OUTPUT PATH
# ============================================================

def create_output_path(member_name, archive_path):

    relative_path = PurePosixPath(member_name)

    # Remove unsafe path components
    safe_parts = [
        part for part in relative_path.parts
        if part not in ("", ".", "..", "/")
    ]

    destination = OUTPUT_DIR.joinpath(*safe_parts)

    destination = destination.with_suffix(".csv")

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Avoid overwriting an existing file
    if destination.exists():

        destination = (
            OUTPUT_DIR
            / archive_path.stem
            / Path(*safe_parts)
        ).with_suffix(".csv")

        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

    return destination


# ============================================================
# CONVERT TAB FILE TO CSV
# ============================================================

def convert_tab_to_csv(file_bytes, output_path):

    text = file_bytes.decode(
        "utf-8",
        errors="replace"
    )

    lines = text.splitlines()

    if not lines:
        return 0

    # Determine delimiter from the first non-empty data line
    sample = next(
        (line for line in lines if line.strip()),
        ""
    )

    if not sample:
        return 0

    if "\t" in sample:
        delimiter = "\t"

    elif "," in sample:
        delimiter = ","

    elif "|" in sample:
        delimiter = "|"

    else:
        delimiter = None

    row_count = 0

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as output_file:

        writer = csv.writer(output_file)

        for line in lines:

            line = line.strip()

            if not line:
                continue

            # Ignore metadata/comment lines
            if line.startswith("#"):
                continue

            if delimiter:

                row = next(
                    csv.reader(
                        [line],
                        delimiter=delimiter
                    )
                )

            else:

                # Fallback for whitespace-separated records
                row = re.split(r"\s+", line)

            row = [
                value.strip()
                for value in row
            ]

            writer.writerow(row)

            row_count += 1

    return row_count


# ============================================================
# PROCESS ONE ARCHIVE
# ============================================================

def process_archive(archive_path):

    print("\nProcessing:", archive_path.name)

    try:

        with tarfile.open(
            archive_path,
            mode="r:*"
        ) as tar:

            members = tar.getmembers()

            rmd_members = [
                member
                for member in members
                if member.isfile()
                and is_rmd_tab(member.name)
            ]

            print(
                "RMD TAB files found:",
                len(rmd_members)
            )

            stats["archives_processed"] += 1

            for member in rmd_members:

                try:

                    file_object = tar.extractfile(member)

                    if file_object is None:
                        continue

                    file_bytes = file_object.read()

                    output_path = create_output_path(
                        member.name,
                        archive_path
                    )

                    rows = convert_tab_to_csv(
                        file_bytes,
                        output_path
                    )

                    if rows == 0:
                        stats["empty_files"] += 1
                        continue

                    stats["converted_files"] += 1

                    stats["total_rows"] += rows

                    stats["total_bytes"] += len(file_bytes)

                    stats["rmd_files_found"] += 1

                    sol = extract_sol(member.name)

                    if sol is not None:
                        sol_numbers.add(sol)

                    print(
                        f"  Converted: {Path(member.name).name}"
                        f" | Rows: {rows}"
                    )

                except Exception as error:

                    stats["failed_files"] += 1

                    errors.append(
                        f"{member.name}: {error}"
                    )

                    print(
                        "  ERROR:",
                        member.name,
                        error
                    )

    except Exception as error:

        stats["failed_archives"] += 1

        errors.append(
            f"{archive_path.name}: {error}"
        )

        print(
            "Archive error:",
            error
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("NASA MSL REMS - RMD ARCHIVE TO CSV CONVERTER")
    print("=" * 75)

    print("\nArchive directory:")
    print(ARCHIVE_DIR)

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    archives = sorted(
        ARCHIVE_DIR.glob("*.tar.xz")
    )

    if not archives:

        print("\nERROR: No .tar.xz archives found.")

        return

    print("\nTotal archives found:", len(archives))

    print("\nOnly RMD .TAB files will be converted.")

    print("RNV: EXCLUDED")
    print("ADR: EXCLUDED")

    # Process all archives
    for archive in archives:

        process_archive(archive)

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print("\n")
    print("=" * 75)
    print("CONVERSION COMPLETED")
    print("=" * 75)

    print(
        "\nArchives processed:",
        stats["archives_processed"]
    )

    print(
        "Archives failed:",
        stats["failed_archives"]
    )

    print(
        "RMD files converted:",
        stats["converted_files"]
    )

    print(
        "Empty files:",
        stats["empty_files"]
    )

    print(
        "Failed files:",
        stats["failed_files"]
    )

    print(
        "Total data rows:",
        f"{stats['total_rows']:,}"
    )

    print(
        "Total input size:",
        f"{stats['total_bytes'] / (1024**3):.3f} GB"
    )

    if sol_numbers:

        print("\nSOL COVERAGE")

        print("Minimum Sol:", min(sol_numbers))

        print("Maximum Sol:", max(sol_numbers))

        print("Unique Sols:", len(sol_numbers))

        missing_sols = sorted(
            set(range(min(sol_numbers), max(sol_numbers) + 1))
            - sol_numbers
        )

        if missing_sols:

            print(
                "Sols without detected RMD files:",
                missing_sols
            )

        else:

            print("No missing Sol numbers detected.")

    # Count final CSV files
    csv_files = list(
        OUTPUT_DIR.rglob("*.csv")
    )

    print("\nCSV files currently in converted_csv:")
    print(f"{len(csv_files):,}")

    print("\nOutput folder:")
    print(OUTPUT_DIR)

    # Save error report
    if errors:

        error_file = OUTPUT_DIR / "conversion_errors.txt"

        with open(
            error_file,
            "w",
            encoding="utf-8"
        ) as file:

            file.write("\n".join(errors))

        print("\nError report:", error_file)

    print("\nConversion process finished.")


if __name__ == "__main__":

    main()
