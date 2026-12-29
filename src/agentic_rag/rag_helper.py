import requests

INSTRUCTIONS = """
Your task is to answer questions from the course participants
based on the provided context.

Use the context to find relevant information and provide accurate
answers. If the answer is not found in the context,
respond with "I don't know."
"""

PROMPT_TEMPLATE = """
QUESTION: {question}

CONTEXT:
{context}
""".strip()

class RAGBase:

    def __init__(
        self,
        index,
        instructions=INSTRUCTIONS,
        prompt_template=PROMPT_TEMPLATE,
        course="llm-zoomcamp",
        model="llama3.2"
    ):
        self.index = index
        self.instructions = instructions
        self.course = course
        self.prompt_template = prompt_template
        self.model = model

    def search(self, query, num_results=5):
        boost_dict = {"question": 3.0, "section": 0.5}
        filter_dict = {"course": self.course}

        return self.index.search(
            query,
            num_results=num_results,
            boost_dict=boost_dict,
            filter_dict=filter_dict
        )

    def build_context(self, search_results):
        lines = []

        for doc in search_results:
            lines.append(doc["section"])
            lines.append("Q: " + doc["question"])
            lines.append("A: " + doc["answer"])
            lines.append("")

        return "\n".join(lines).strip()

    def build_prompt(self, query, search_results):
        context = self.build_context(search_results)
        return self.prompt_template.format(
            question=query, context=context
        )

    def llm(self, prompt):

        url = "http://localhost:11434/api/generate"
        payload = {
            "model": self.model,
            "system": self.instructions,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_ctx": 2048,
                "num_predict": 256,
                "temperature": 0
            }
        }
        response = requests.post(
            url,
            json=payload,
            timeout=300
        )
        response.raise_for_status()
        return response.json()["response"]

    def rag(self, question):

        search_results = self.search(question)
        print("Got Search Result .......")
        # print(search_results)

        prompt = self.build_prompt(question, search_results)
        print("Built prompt .......")
        # print(prompt)
        answer = self.llm(prompt)
        print("Generated response.......")
        return answer
