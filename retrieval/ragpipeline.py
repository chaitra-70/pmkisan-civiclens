import requests
from hybrid_search import retrieve_context
# Ollama configuration
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:3b"
def generate_answer(question):
    retrieved_chunks = retrieve_context(
        question,
        top_k=1,
        neighbor_window=1
    )
    retrieved_chunks = retrieve_context(
        question,
        top_k=3,
        neighbor_window=1
    )
    for chunk in retrieved_chunks:
        print(
            f"Chunk: {chunk['chunk_id']} | "
            f"Pages: {chunk['start_page']}-{chunk['end_page']}"
        )
    if not retrieved_chunks:
        return "No relevant information found in the document."
    #Prepare context with page numbers
    context = ""
    for chunk in retrieved_chunks:
        context += (
            f"\n[Page {chunk['start_page']}-"
            f"{chunk['end_page']}]\n"
            f"{chunk['text']}\n"
        )

    #Build the prompt
    prompt = f"""
    You are a precise document information extraction assistant.
    Your task is to extract information from the supplied context.
    STRICT RULES:
    1. Extract every category explicitly mentioned as excluded.
    2. Do not invent additional categories.
    3. Do not reverse conditions such as greater than and less than.
    4. Preserve every exception exactly as written.
    5. Do not confuse an exception with an excluded category.
    6. Include the page number for each category.
    7. Do not add information from your own knowledge.
    DOCUMENT CONTEXT:
    {context}
    QUESTION:
    {question}
    Return the answer under these headings:
    A. Government officials and public representatives
    B. Government employees
    C. Pensioners
    D. Income-tax payers
    E. Professionals
    F. Exceptions
    If a category is not mentioned in the context, write:
    "Not specified in the supplied context."
    """
    print(context)
    #Sending prompt to Ollama
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False
        },
        timeout=180
    )
    response.raise_for_status()
    result = response.json()
    #Return generated answer
    return result["response"].strip()
#Run the RAG pipeline
if __name__ == "__main__":
    print("===== CivicLens AI =====")
    question = input("\nAsk a question about PM-KISAN: ")
    print("\nGenerating answer...\n")
    try:
        answer = generate_answer(question)
        print("ANSWER:")
        print(answer)
    except requests.exceptions.ConnectionError:
        print("Cannot connect to Ollama. Make sure Ollama is running.")
    except requests.exceptions.RequestException as error:
        print("Ollama API error:", error)
