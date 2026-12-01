## Engineering Challenges, Root Causes & Solutions

During development, several integration, retrieval, API, and model-behaviour issues were identified. Instead of applying quick fixes, each issue was investigated to understand its root cause and implement a maintainable solution.

### 1. Migrating from Google Colab to a Local Python Project

**Problem:**
The original notebook depended on Google Colab-specific functionality and notebook-level execution. This made it difficult to maintain, test, and deploy as a standalone application.

**Root Cause:**
- API keys were accessed through `google.colab.userdata`.
- Different components were implemented in notebook cells rather than independent modules.
- Data ingestion, retrieval, agent logic, voice processing, and UI were tightly coupled.

**Solution:**
- Reorganised the notebook into a modular Python application.
- Created separate packages for ingestion, RAG, agents, voice, and UI.
- Moved credentials into environment variables using `python-dotenv`.
- Added `.env.example` to document required environment variables without exposing secrets.
- Created independent test modules for individual components.

**Outcome:** A modular project structure that is easier to test, maintain, and extend.

---

### 2. Handling PDF Downloads and Document Ingestion

**Problem:**
Financial reference documents needed to be downloaded and processed reliably without manually uploading PDFs every time.

**Root Cause:**
The original notebook loaded documents directly from remote URLs, without a persistent local caching strategy.

**Solution:**
- Implemented PDF downloading using `requests`.
- Added HTTP error handling and PDF file validation.
- Cached downloaded documents under `data/documents/`.
- Used `PyPDFLoader` to extract page-level content and metadata.
- Used `RecursiveCharacterTextSplitter` with:
  - Chunk size: 1,000 characters
  - Chunk overlap: 200 characters
- Stored source filename, source URL, and page information in document metadata.

**Outcome:**
- Successfully loaded 167 PDF pages.
- Generated 502 document chunks.
- Subsequent executions reuse locally cached PDFs instead of downloading them again.

---

### 3. Embedding Generation and Persistent Vector Storage

**Problem:**
The application needed semantic search over financial documents without repeatedly generating embeddings on every execution.

**Root Cause:**
The original notebook used an in-memory workflow, which was not suitable for a persistent local application.

**Solution:**
- Integrated `HuggingFaceEmbeddings`.
- Used `sentence-transformers/all-mpnet-base-v2` for semantic embeddings.
- Integrated ChromaDB using `langchain-chroma`.
- Configured persistent storage under `chroma_db/`.
- Added collection-existence and collection-count checks to avoid unnecessarily re-embedding existing documents.

**Outcome:**
Successfully generated and stored embeddings for all 502 chunks. Semantic retrieval returned relevant SEBI passages for investment-related questions.

**Additional observation:**
Hugging Face displayed an unauthenticated-request warning during model loading. This was a rate-limit and download-performance warning, not an embedding-generation failure. The model loaded successfully, so a Hugging Face token was not required for the current workflow.

---

### 4. Building a Reliable Financial Document Retriever

**Problem:**
The application needed to return relevant financial information along with its original source and page number.

**Root Cause:**
A basic vector search result alone does not provide a convenient structured response for downstream agent tools.

**Solution:**
Implemented a dedicated retrieval function in `app/rag/retriever.py`.

It:
- Validates user questions.
- Performs similarity search against ChromaDB.
- Retrieves the top three relevant chunks by default.
- Extracts content, source filename, page number, and source URL.
- Returns structured results to the agent layer.

**Outcome:**
The agent can retrieve financial information with document-level and page-level references.

---

### 5. Handling Market Price API Integration

**Problem:**
The application needed to provide current gold and silver spot prices in Indian rupees rather than relying on the LLM's potentially outdated knowledge.

**Root Cause:**
LLMs do not inherently have guaranteed access to live market prices. Generating an answer from model knowledge could result in outdated or fabricated values.

**Solution:**
- Integrated the Gold API.
- Used the XAU symbol for gold and XAG for silver.
- Requested prices in INR.
- Converted troy-ounce prices into per-gram prices using 31.1035 grams per troy ounce.
- Added request timeouts and HTTP error handling.
- Validated API responses before processing.
- Included the update timestamp and data source in the tool response.
- Rejected unsupported asset names.

**Outcome:**
Successfully retrieved gold and silver spot prices with timestamps and converted prices per gram.

**Important distinction:**
The API returns a spot-price reference, not the final retail price of jewellery. Purity, making charges, applicable taxes, and dealer pricing can affect the purchase price.

---

### 6. AssemblyAI Incorrectly Detecting the Spoken Language

**Problem:**
During voice testing, English speech was incorrectly detected as Hindi.

**Root Cause:**
AssemblyAI's automatic language detection selected the wrong language for the supplied recording.

**Solution:**
Explicitly configured the transcription service to use English:

```python
config = aai.TranscriptionConfig(language_code="en")
transcriber = aai.Transcriber(config=config)
transcript = transcriber.transcribe(audio_path)
```

**Outcome:**
English voice questions were transcribed correctly during testing.

---

### 7. Handling Voice Response Generation and Audio Storage

**Problem:**
The application needed to convert generated financial answers into audio and retain the generated files for playback.

**Root Cause:**
Temporary file handling was not sufficient for a reusable local application workflow.

**Solution:**
- Integrated Murf for text-to-speech generation.
- Used the `en-US-natalie` voice.
- Downloaded generated audio from the Murf response.
- Saved the generated MP3 under `audio/generated/`.
- Returned the generated file path for playback.

**Outcome:**
Successfully tested speech-to-text and text-to-speech independently.

---

### 8. Gemini Model Availability Error

**Problem:**
The initial Gemini agent execution failed with:

```text
GoogleModelNotFoundError: 404 NOT_FOUND

This model models/gemini-2.5-flash is no longer
available to new users.
```

**Root Cause:**
The configured Gemini 2.5 Flash model was unavailable to new users through the API account being used.

**Solution:**
Changed the model configuration to Gemini 3.1 Flash-Lite:

```python
model = init_chat_model(
    "gemini-3.1-flash-lite",
    model_provider="google_genai",
    api_key=GEMINI_API_KEY,
    temperature=0,
)
```

**Outcome:**
The Gemini agent successfully connected to the model and generated responses for all three test questions.

---

### 9. Gemini Returning Structured Content Instead of a Plain String

**Problem:**
The agent initially printed responses as Python lists containing text blocks and additional metadata instead of clean, readable answers.

**Root Cause:**
The Gemini integration returned structured message content rather than a simple string.

**Solution:**
Updated the test logic to inspect the final message content and extract text blocks when the content is returned as a list.

**Outcome:**
The test output now displays readable AI-generated responses.

---

### 10. Gemini Answering Without Calling the RAG Tool

**Problem:**
For the question:

"What should individuals consider before investing?"

Gemini initially generated a detailed answer without invoking `search_finance_docs`.

**Root Cause:**
The model could answer general investment questions from its pretrained knowledge. The original tool instructions did not sufficiently enforce retrieval for financial education questions.

**Solution:**
Strengthened the system prompt with explicit tool-selection rules.

The agent was instructed to call `search_finance_docs` for:
- Investment principles.
- Financial planning.
- Diversification.
- Risk management.
- SEBI guidelines.
- Tax and GST questions.

Also added instructions to mention document sources and page numbers when retrieved information is used.

**Outcome:**
Verified that the investment question invoked `search_finance_docs` and retrieved three relevant SEBI passages.

The generated response included references to the SEBI Financial Education Booklet and its corresponding page numbers.

---

### 11. Incorrect Tool Selection for Gold Jewellery Questions

**Problem:**
For the question:

"Explain the difference between gold spot price and the retail price of a gold chain."

Gemini initially called `get_market_price`, even though the user had not requested a current price.

**Root Cause:**
The question contained the word "gold", which made the model associate it with the market-price tool rather than recognising the conceptual and taxation-related intent.

**Solution:**
Refined the system prompt to distinguish between:
- Current gold or silver price requests.
- Conceptual questions about gold pricing.
- Jewellery retail pricing and GST questions.
- Combined questions requiring both market data and document retrieval.

The agent was instructed to prioritise `search_finance_docs` for conceptual comparisons and tax-related information, and use `get_market_price` only when a current price is explicitly requested or needed for a calculation.

**Outcome:**
Verified that the jewellery comparison question invoked `search_finance_docs` instead of automatically calling the market-price API.

---

### 12. Preventing Incorrect GST Generalisation

**Problem:**
The retrieved GST document contained an entry for gold in unwrought or semi-manufactured forms. This information could be incorrectly applied to finished gold jewellery.

**Root Cause:**
Different forms of gold are classified under different product categories. Retrieving a tax entry for raw or semi-manufactured gold does not establish the applicable GST treatment for finished jewellery.

**Solution:**
Added a tax-rate accuracy rule to the system prompt:

- Distinguish raw gold, semi-manufactured gold, and finished gold jewellery.
- Never apply a rate from one category to another without supporting evidence.
- State a specific rate only when the retrieved source supports the exact product category and relevant date.
- If the source is insufficient, explicitly recommend verification against the latest official GST notification.

**Outcome:**
The agent's instructions now discourage unsupported GST claims and distinguish between retrieved evidence and assumptions.

**Source limitation:**
The GST Ready Reckoner currently used in the project is hosted on a third-party website and contains rates stated as of 22 September 2025. The document itself explains that official Gazette notifications carry legal authority. It should not be treated as the final authority for current tax advice.

---

## Testing and Validation Summary

The following components have been independently tested:

| Component | Validation |
|---|---|
| PDF ingestion | 167 pages loaded and 502 chunks generated |
| Embeddings | Successfully generated using Hugging Face |
| ChromaDB | Persistent vector storage created |
| Retriever | Relevant financial passages retrieved |
| Document search tool | SEBI and GST content returned with metadata |
| Market price tool | Gold and silver prices retrieved |
| Voice transcription | English speech successfully transcribed |
| Voice generation | Murf audio successfully generated |
| Gemini agent | Successfully connected using Gemini 3.1 Flash-Lite |
| Investment question | Verified RAG tool invocation |
| Gold price question | Verified market-price tool invocation |
| Jewellery comparison | Verified document-search tool invocation |

## Known Limitations and Future Improvements

- Improve retrieval quality for questions requiring exact tax provisions and product classifications.
- Verify tax-related content against current official government notifications.
- Add more authoritative financial documents from SEBI, RBI, and official government sources.
- Improve citation formatting and make source references available in the user interface.
- Add automated evaluation of retrieval quality and answer faithfulness using RAGAS.
- Improve handling of ambiguous questions that may require multiple tools.
- Add retry and fallback strategies for external API failures.
- Implement the Gradio interface for combined text and voice interaction.
- Add deployment, monitoring, and production-readiness improvements.

**Engineering principle:** A financial AI assistant should not simply generate convincing answers. It should select the correct tools, retrieve relevant evidence, communicate uncertainty, and avoid presenting unsupported financial or tax information as fact.