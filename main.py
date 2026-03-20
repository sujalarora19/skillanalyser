from langgraph.graph import StateGraph, START, END

from langchain_google_genai import ChatGoogleGenerativeAI 
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from typing import TypedDict, Annotated, Literal, Union, List, Dict
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage

import operator
import math

import time
import requests

import os
load_dotenv(override=True)

def create_llm():
    google_api_key = os.getenv("GOOGLE_API_KEY")
    if not google_api_key:
        return {"error": "GOOGLE_API_KEY environment variable not set."}

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=google_api_key, temperature=0)
    # llm = init_chat_model(
    #     "gpt-4o",                       # or your model identifier if it maps to the provider
    #     model_provider="google_vertexai",        # use the OpenAI integration (OpenRouter sits behind openai-compatible clients)
    #     temperature=0,
    #     top_p=1,
    #     openai_api_key=google_api_key,               # or api_key / api_key_name depending on provider integration
    #     openai_api_base="https://openrouter.ai/api/v1",  # pass the custom base URL here
    #     max_retries=3,
    #     max_tokens=2096,
        
    # )
    return llm
class Skillmatcher(BaseModel):
    implicitly_mentioned: List[str] = Field(description="Skills that are implied only by tech/software directly. Eg: 'experience with aws' implies 'cloud services' , only one-one relation.")
    explicitly_mentioned: List[str] = Field(description="Skills that are clearly stated, but missed due to spelling mismatches/acronyms/aliases.")
    Summary : str = Field(description="Keep it short. Explain why those implicit skills were matched. Explain in a way that user know these assumptions were made while matching. Eg. Tell them : You had aws expertise, so we inferred you have cloud deployment skills.")


structured_model=create_llm().with_structured_output(Skillmatcher)
k=structured_model.invoke(""" 
                          This is the Missing Skills : {}
                          and these are the skills in the resume : {}
                          out of these how many are explicitly or implicitly present in resume? avoid long implicit relations, only one-one relation.
                          """)
print(k.implicitly_mentioned)
print(k.explicitly_mentioned)
print(k.Summary)

                