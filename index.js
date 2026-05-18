import * as dotenv from 'dotenv';
dotenv.config();

import { PDFLoader } from '@langchain/community/document_loaders/fs/pdf';
import { RecursiveCharacterTextSplitter  } from '@langchain/textsplitters';
import { GoogleGenerativeAIEmbeddings } from '@langchain/google-genai';
import { Pinecone } from '@pinecone-database/pinecone';
import { PineconeStore } from '@langchain/pinecone';


// Load PDF first
async function loadPDF() {
  const PDF_PATH = './DSA.pdf';
  const pdfLoader = new PDFLoader(PDF_PATH);
  const rawDocs = await pdfLoader.load();
  console.log('Pdf loaded');


// Chunking whole Docs using Langchain textspitter

const textSplitter = new RecursiveCharacterTextSplitter({
    chunkSize: 2000,
    chunkOverlap: 500,
  });
const chunkedDocs = await textSplitter.splitDocuments(rawDocs);
console.log('Chunking completed');

// Vector Embedding using OpenAIEmbeddings

const embeddings = new GoogleGenerativeAIEmbeddings({
    apiKey: process.env.GEMINI_API_KEY,
    model: 'text-embedding-004',
  });
console.log('Embedding completed');

// Initialize Pinecone make a connection with Pinecone

const pinecone = new Pinecone();
const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME);
console.log('Pinecone connected');

// Langchain (Chunking , Embedding , Database)

await PineconeStore.fromDocuments(chunkedDocs, embeddings, {
    pineconeIndex,
    maxConcurrency: 5,
  });
console.log('Data stored in Pinecone');
}


loadPDF();

