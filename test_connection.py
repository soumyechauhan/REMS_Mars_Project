import requests

url = "https://atmos.nmsu.edu/PDS/data/PDS4/msl_rems_bundle/data_calibrated/"

headers = {
    "User-Agent": "Mozilla/5.0",
    "Connection": "close",
    "Accept": "text/html,*/*"
}

session = requests.Session()
session.headers.update(headers)

try:
    response = session.get(
        url,
        timeout=(30, 60),
        stream=True
    )

    print("Status:", response.status_code)
    print("Server:", response.headers.get("Server"))

    response.raise_for_status()

    content = response.raw.read(100000)

    print("Downloaded HTML bytes:", len(content))
    print("\nConnection successful!")

    response.close()

except requests.RequestException as error:
    print("Connection failed:", error)

finally:
    session.close()
