from app import app

client = app.test_client()

# Test 1: Get all lectures
response = client.get("/api/lectures")

print("ALL LECTURES:")
print(response.get_json())


# Test 2: Get the first lecture
response = client.get("/api/lectures/1")

print("\nSINGLE LECTURE:")
print(response.get_json())