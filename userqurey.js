import * as dotenv from 'dotenv';
dotenv.config();
import readlineSync from 'readline-sync';
import { GoogleGenerativeAIEmbeddings } from '@langchain/google-genai';
import { Pinecone } from '@pinecone-database/pinecone';
import { GoogleGenAI } from "@google/genai";

const ai = new GoogleGenAI({});
const History = [] // History of the conversation ( user , Bot)

async function chatting(question){

  // Convert into verctor first

  const embeddings = new GoogleGenerativeAIEmbeddings({
    apiKey: process.env.GEMINI_API_KEY,
    model: 'text-embedding-004',
    });
 
 const queryVector = await embeddings.embedQuery(question); 

// Make a connection with Pinecone

const pinecone = new Pinecone();
const pineconeIndex = pinecone.Index(process.env.PINECONE_INDEX_NAME);

// Now search vertor DB

const searchResults = await pineconeIndex.query({
    topK: 10, // Top 10 results
    vector: queryVector,
    includeMetadata: true,
    });

// Now extract top 10 results to MetaData part in text form

const context = searchResults.matches
                   .map(match => match.metadata.text)
                   .join("\n\n---\n\n");

// Now this context send to our LLM (Gemini)

    const response = await ai.models.generateContent({
    model: "gemini-2.0-flash",
    contents: [
    ...History,
    { role: "user", parts: [{ text: `Context:\n${context}\n\nQuestion:\n${question}` }] }
  ],
    config: {
      systemInstruction: `You have to behave like a Data Structure and Algorithm Expert.
    You will be given a context of relevant information and a user question.
    Your task is to answer the user's question based ONLY on the provided context.
    If the answer is not in the context, you must say "I could not find the answer in the provided document."
    Keep your answers clear, concise, and educational.

      
      Context: ${context}
      `,
    // Instructions for the LLM how you can behave

    },
   });


   // Add user question to history

   History.push({
    role:'user',
    parts:[{text:question}]
  })

   History.push({
    role:'model',
    parts:[{text:response.text}]
  })
  console.log("\n");
  console.log(response.text,"\n");

}

async function main(){
   const userProblem = readlineSync.question("Ask a question about DSA: ");
   await chatting(userProblem);
   main();
}


main();