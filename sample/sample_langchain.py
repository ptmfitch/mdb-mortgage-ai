import os
from langchain_azure_ai.chat_models import AzureAIChatCompletionsModel

model = AzureAIChatCompletionsModel(
    endpoint="https://peter-fitch-demo-resource.cognitiveservices.azure.com/models",
    credential=os.environ["AZURE_OPENAI_API_KEY"],
    model="Mistral-large-3",
)

# response = model.invoke("Say hello")

# from langchain_core.messages import HumanMessage, SystemMessage
#
# messages = [
#     SystemMessage(content="Translate the following from English into Italian"),
#     HumanMessage(content="hi!"),
# ]
#
# response = model.invoke(messages)

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

system_template = "Translate the following into {language}:"
prompt_template = ChatPromptTemplate.from_messages(
    [("system", system_template), ("user", "{text}")]
)

from langchain_core.output_parsers import StrOutputParser

parser = StrOutputParser()

chain = prompt_template | model | parser

response = chain.invoke({"language": "italian", "text": "hi"})

print(response)