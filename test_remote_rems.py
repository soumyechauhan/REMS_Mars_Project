import pandas as pd

manifest = pd.read_csv("rems_sol_3900_4967_manifest.csv")

print("Available columns:")
print(manifest.columns.tolist())

print("\nFirst dataset URL:")
url = manifest.iloc[0]["url"]

print(url)

print("\nTesting remote access...")

import requests

response = requests.get(
    url,
    headers={"Range": "bytes=0-5000"},
    timeout=60
)

print("HTTP status:", response.status_code)
print(response.text[:2000])
