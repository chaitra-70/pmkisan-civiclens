# CivicLens AI – Government Scheme PM KISAN Q&A Assistant

It is a backend implementation of a Retrieval-Augmented Generation (RAG) system designed to answer questions from the PM-KISAN operational guidelines.
The system processes a PDF document, generates embeddings, retrieves relevant text using semantic and keyword-based search, and and passes the retrieved context to a locally running Large Language Model (LLM) to generate responses.

## Features
- PDF text extraction
- Page-aware text chunking with overlap
- Semantic search using sentence embeddings
- Keyword-based retrieval using BM25
- Hybrid retrieval using Reciprocal Rank Fusion (RRF)
- Neighboring chunk context assembly
- Local answer generation using Ollama

## Tech Stack
- Python 3.11
- Sentence Transformers
- NumPy
- Pandas
- BM25
- Ollama
- Llama 3.2 (3B)

## Project Architecture
PDF Document → Text Extraction → Chunking → Embedding Generation → Hybrid Retrieval → Context Assembly → LLM → Answer

