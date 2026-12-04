from app import app

client = app.test_client()

# Ask a question about lecture ID 1
response = client.post("/api/chat", json={
    "lecture_id": 1,
    "question": "What is supervised learning?"
})

print("CHATBOT RESPONSE:")
print(response.get_json())


# Retrieve saved chat history
history_response = client.get("/api/lectures/1/chat")

print("\nSAVED CHAT HISTORY:")
print(history_response.get_json())