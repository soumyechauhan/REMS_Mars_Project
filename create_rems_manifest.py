import csv
import re
import time
import requests

API = (
    "https://pds.nasa.gov/api/search/1/products/"
    "urn:nasa:pds:msl_rems:data_calibrated::1.0/members"
)

QUERY = (
    '(pds:Time_Coordinates.pds:start_date_time ge '
    '"2023-07-01T00:00:00Z" and '
    'pds:Time_Coordinates.pds:start_date_time lt '
    '"2026-10-01T00:00:00Z")'
)

LIMIT = 500
MIN_SOL = 3900
MAX_SOL = 4967

session = requests.Session()
session.headers.update({"Accept": "application/json"})

search_after = None
products = {}
page = 0

print("Retrieving calibrated REMS product metadata...")

while True:
    params = [
        ("limit", LIMIT),
        ("sort", "ops:Harvest_Info.ops:harvest_date_time"),
        ("q", QUERY),
    ]

    if search_after:
        params.append(("search-after", search_after))

    response = session.get(API, params=params, timeout=120)
    response.raise_for_status()

    result = response.json()
    batch = result.get("data", [])

    if not batch:
        break

    page += 1

    for product in batch:
        products[product["id"]] = product

    print(
        f"Page {page}: received {len(batch)} products; "
        f"unique products collected: {len(products)}"
    )

    last_product = batch[-1]

    harvest = last_product.get("properties", {}).get(
        "ops:Harvest_Info.ops:harvest_date_time", []
    )

    if not harvest:
        raise RuntimeError(
            "Missing harvest timestamp; cannot safely paginate."
        )

    next_search_after = harvest[0]

    if next_search_after == search_after:
        raise RuntimeError(
            "Pagination made no progress. Stopping to avoid a loop."
        )

    search_after = next_search_after

    if len(batch) < LIMIT:
        break

    time.sleep(0.2)

print("\nTotal unique products retrieved:", len(products))

manifest = []
seen_urls = set()

for product in products.values():
    props = product.get("properties", {})

    urls = props.get("ops:Data_File_Info.ops:file_ref", [])
    names = props.get("ops:Data_File_Info.ops:file_name", [])
    sizes = props.get("ops:Data_File_Info.ops:file_size", [])

    for index, url in enumerate(urls):
        if not url.upper().endswith(".TAB"):
            continue

        match = re.search(r"/SOL(\d{5})/", url, re.IGNORECASE)

        if not match:
            continue

        sol = int(match.group(1))

        if not MIN_SOL <= sol <= MAX_SOL:
            continue

        if url in seen_urls:
            continue

        seen_urls.add(url)

        filename = (
            names[index]
            if index < len(names)
            else url.rsplit("/", 1)[-1]
        )

        size = sizes[index] if index < len(sizes) else ""

        manifest.append({
            "sol": sol,
            "filename": filename,
            "url": url,
            "size_bytes": size,
            "product_id": product["id"],
        })

manifest.sort(key=lambda x: (x["sol"], x["filename"]))

output = "rems_sol_3900_4967_manifest.csv"

with open(output, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "sol",
            "filename",
            "url",
            "size_bytes",
            "product_id",
        ],
    )
    writer.writeheader()
    writer.writerows(manifest)

sols = sorted(set(row["sol"] for row in manifest))

print("\n========== MANIFEST SUMMARY ==========")
print("Products retrieved:", len(products))
print("TAB files selected:", len(manifest))
print("Distinct Sols:", len(sols))

if sols:
    print("First Sol:", sols[0])
    print("Last Sol:", sols[-1])
    print("Missing Sols:", len(set(range(MIN_SOL, MAX_SOL + 1)) - set(sols)))

    print("\nFirst 10 files:")
    for row in manifest[:10]:
        print(row["sol"], row["filename"], row["size_bytes"])

    print("\nLast 10 files:")
    for row in manifest[-10:]:
        print(row["sol"], row["filename"], row["size_bytes"])

print("\nManifest saved to:", output)
