from langchain_milvus import Milvus
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document
from uuid import uuid4

def setup_store():
    URI = "./milvus_example.db"

    embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

    vector_store = Milvus(embeddings, connection_args={"uri": URI},)

    docs = [
        Document(page_content="Parking Lot A has 50 spaces and is open 24/7."),
        Document(page_content="Parking Lot B has 30 spaces and is open from 6 AM to 11 PM."),
        Document(page_content="Hourly parking rate is $5 per hour."),
        Document(page_content="Daily parking rate is $20 per day."),
        Document(page_content="Reservations can be canceled up to 1 hour before start time."),
        Document(page_content="Electric vehicle charging is available in Parking Lot A."),
        Document(page_content="Handicapped parking spaces are available in all parking lots.")
    ]
    uuids = [str(uuid4()) for _ in range(len(docs))]
    vector_store.drop()
    vector_store.add_documents(documents=docs, ids=uuids)
    return vector_store