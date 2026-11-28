

BASE_URL = "https://jsonplaceholder.typicode.com"

def explain_status(code):
    messages = {
        200: "OK - Request successful",
        201: "Created - Resource created successfully",
        400: "Bad Request - Invalid request",
        401: "Unauthorized - Authentication required",
        404: "Not Found - Resource not found",
        500: "Internal Server Error"
    }

    return messages.get(code, "Unknown Status Code")


response = requests.get(f"{BASE_URL}/users")

print("First 5 Users:")

if response.status_code == 200:
    users = response.json()

    for user in users[:5]:
        print(f"{user['id']} - {user['name']} - {user['email']}")


post_data = {
    "title": "Python REST API",
    "body": "Learning REST API using requests library",
    "userId": 1
}

response = requests.post(f"{BASE_URL}/posts", json=post_data)

post = response.json()

print(f"\nPOST: {response.status_code}, id: {post['id']}")


put_data = {
    "id": 1,
    "title": "Updated Title",
    "body": "Updated post content",
    "userId": 1
}

put_response = requests.put(
    f"{BASE_URL}/posts/1",
    json=put_data
)


patch_data = {
    "title": "Partially Updated Title"
}

patch_response = requests.patch(
    f"{BASE_URL}/posts/1",
    json=patch_data
)

delete_response = requests.delete(f"{BASE_URL}/posts/1")

print(
    f"PUT: {put_response.status_code} | "
    f"PATCH: {patch_response.status_code} | "
    f"DELETE: {delete_response.status_code}"
)


response = requests.get(f"{BASE_URL}/posts/9999")

if response.status_code == 404:
    print(f"GET /posts/9999 -> {response.status_code} Not found")
else:
    print(f"GET /posts/9999 -> {response.status_code}")


print("\nHTTP Status Code Messages:")

codes = [200, 201, 400, 401, 404, 500]

for code in codes:
    print(f"{code}: {explain_status(code)}")
