from category_embedder import prepare_category_embeddings
from similarity import get_top_categories
from sentence_transformers import SentenceTransformer

def main():
    # Prepare or load category embeddings
    category_ids, category_names, category_embeds = prepare_category_embeddings()
    model = SentenceTransformer('all-MiniLM-L6-v2')
    # Ask user for a question
    question = input("Enter your question: ")
    # Get top categories
    top5, all_scores = get_top_categories(question, category_ids, category_names, category_embeds, model, top_k=5)
    print("All category scores:")
    for cid, cname, score in all_scores:
        print(f"ID: {cid}, Score: {score:.4f}, Category: {cname}")
    print("\nTop 5 categories:")
    final_list = []
    for cid, cname, score in top5:
        print(f"ID: {cid}, Score: {score:.4f}, Category: {cname}")
        final_list.append(cname)

if __name__ == "__main__":
    main()