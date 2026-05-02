from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer('all-MiniLM-L6-v2')

def get_similarity_score(original, answers):
    original_emb = model.encode([original])

    scores = []
    for ans in answers:
        emb = model.encode([ans])
        sim = cosine_similarity(original_emb, emb)[0][0]
        scores.append(sim)

    return sum(scores) / len(scores)