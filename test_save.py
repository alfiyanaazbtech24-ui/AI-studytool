from app import app
import database

sample_lecture = """
Machine learning is a branch of artificial intelligence.
It allows computers to learn from data without being
explicitly programmed. Supervised learning uses labelled
data, while unsupervised learning works with unlabelled data.
"""

client = app.test_client()

response = client.post("/api/summarize", json={
    "title": "Machine Learning Basics",
    "lecture": sample_lecture
})

print("API RESPONSE:")
print(response.get_json())

print("\nSAVED LECTURES:")
lectures = database.get_all_lectures()

for lecture in lectures:
    print(lecture)