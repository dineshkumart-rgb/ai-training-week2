
import os
import json
import requests
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Read API key
API_KEY = os.getenv("API_KEY")

# Headers
headers = {
    "X-API-Key": API_KEY
}


# ---------------------------------
# 1. Send API key to httpbin
# ---------------------------------

try:
    response = requests.get(
        "https://httpbin.org/headers",
        headers=headers,
        timeout=5
    )

    response.raise_for_status()

    data = response.json()

    received_key = data.get("headers", {}).get("X-Api-Key")

    print("Server received key:", received_key)

except requests.exceptions.Timeout:
    print("Request timed out")

except requests.exceptions.ConnectionError:
    print("Connection error occurred")

except requests.exceptions.HTTPError as e:
    print("HTTP error:", e)


# ---------------------------------
# 2. Handle timeout (3 seconds)
# ---------------------------------

try:
    response = requests.get(
        "https://httpbin.org/delay/10",
        timeout=3
    )

    response.raise_for_status()

except requests.exceptions.Timeout:
    print("Timeout after 3 seconds: please try again")

except requests.exceptions.ConnectionError:
    print("Connection error occurred")


# ---------------------------------
# 3. Handle HTTP 500 error
# ---------------------------------

try:
    response = requests.get(
        "https://httpbin.org/status/500",
        timeout=5
    )

    response.raise_for_status()

except requests.exceptions.HTTPError:
    print("Server error 500 handled")

except requests.exceptions.Timeout:
    print("Request timed out")

except requests.exceptions.ConnectionError:
    print("Connection error occurred")


# ---------------------------------
# 4. Parse nested JSON response
# ---------------------------------

nested_json = {
    "user": {
        "name": "John",
        "details": {
            "age": 25,
            "city": "Chennai"
        }
    }
}

# Extract nested values using get()
name = nested_json.get("user", {}).get("name")
age = nested_json.get("user", {}).get("details", {}).get("age")
city = nested_json.get("user", {}).get("details", {}).get("city")

result = {
    "name": name,
    "age": age,
    "city": city
}

# Save result to result.json
with open("result.json", "w") as file:
    json.dump(result, file, indent=4)

print("JSON data saved successfully")


# ---------------------------------
# 5. BONUS: Retry function
# ---------------------------------

def safe_get(url):
    for attempt in range(1, 4):

        try:
            response = requests.get(url, timeout=5)
            response.raise_for_status()
            return response

        except requests.exceptions.Timeout:
            print(f"Timeout: Attempt {attempt}/3")

            if attempt == 3:
                print("Maximum retries reached")
                return None

        except requests.exceptions.ConnectionError:
            print("Connection error occurred")
            return None

        except requests.exceptions.HTTPError as e:
            print("HTTP error:", e)
            return None


# Test retry function
safe_get("https://httpbin.org/delay/10")
