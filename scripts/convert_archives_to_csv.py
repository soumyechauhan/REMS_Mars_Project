import tarfile
import csv
from pathlib import Path

BASE_DIR = Path.cwd()

ARCHIVE_DIR = BASE_DIR / "archives"
OUTPUT_DIR = BASE_DIR / "converted_csv"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

archives = sorted(ARCHIVE_DIR.glob("*.tar.xz"))

print("Total archives:", len(archives))

converted = 0
failed = 0

for archive in archives:

    print(f"\nProcessing archive: {archive.name}")

    try:
        with tarfile.open(archive, "r:xz") as tar:

            for member in tar:

                if not member.isfile():
                    continue

                if not member.name.lower().endswith(".tab"):
                    continue

                # Prevent unsafe archive paths
                member_path = Path(member.name)

                if member_path.is_absolute() or ".." in member_path.parts:
                    print("Skipping unsafe path:", member.name)
                    continue

                output_path = (
                    OUTPUT_DIR / member_path
                ).with_suffix(".csv")

                output_path.parent.mkdir(
                    parents=True, exist_ok=True
                )

                source = tar.extractfile(member)

                if source is None:
                    continue

                with source, open(
                    output_path, "w",
                    encoding="utf-8",
                    newline=""
                ) as destination:

                    reader = csv.reader(
                        source.read().decode(
                            "utf-8", errors="replace"
                        ).splitlines(),
                        delimiter=","
                    )

                    writer = csv.writer(destination)

                    writer.writerows(reader)

                converted += 1

                print("Converted:", member.name)

    except Exception as e:
        failed += 1
        print("Archive failed:", archive.name, e)

print("\n========== SUMMARY ==========")
print("Archives:", len(archives))
print("Converted TAB files:", converted)
print("Failed archives:", failed)
print("Output:", OUTPUT_DIR)
