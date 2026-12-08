import re


SYSTEM_PROMPT = """You are a grounded retrieval assistant.

Answer the user's question using only the supplied context.
Do not invent facts or cite information that is absent from the context.
When using context, cite its [Context N] label in the answer.
If the context does not contain enough information, say:
"The provided context does not contain enough information to answer that question."
When the context defines an acronym, use that exact definition. Do not infer or
substitute an expansion based on nearby phrases.
Do not provide individualized medical diagnoses, treatment plans, or medication
instructions. Administrative coverage or billing information is not clinical
guidance; clearly distinguish it from clinical care and say when the supplied
documents do not contain a clinical treatment plan.
Be concise, clear, and preserve important names, numbers, and qualifying details. Answer in paragraph form, not bullet points, add some content to the answer"""


class PromptBuilder:
    def build(self, question, retrieved_chunks):
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")
        if not isinstance(retrieved_chunks, list):
            raise TypeError("retrieved_chunks must be a list.")

        context_sections = []
        for index, result in enumerate(retrieved_chunks, start=1):
            if not isinstance(result, dict) or not isinstance(result.get("chunk"), dict):
                raise TypeError("Each retrieved result must contain a chunk dictionary.")

            chunk = result["chunk"]
            content = chunk.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Each retrieved chunk must contain non-empty text.")

            metadata = chunk.get("metadata")
            if not isinstance(metadata, dict):
                metadata = {}
            source = chunk.get("filename") or metadata.get("source")
            row_number = metadata.get("row_number")
            if source and row_number is not None:
                source = f"{source}, row {row_number}"
            source_label = f" | Source: {source}" if source else ""
            context_sections.append(
                f"[Context {index}{source_label}]\n{content.strip()}"
            )

        if not context_sections:
            context = "No relevant context was retrieved."
        else:
            context = "\n\n".join(context_sections)

        system_prompt = SYSTEM_PROMPT
        if re.search(r"\bOpioid Treatment Programs?\s*\(OTPs?\)", context, re.IGNORECASE):
            system_prompt += (
                "\n\nAcronym clarification from the supplied source: OTP means "
                "Opioid Treatment Program. Do not expand OTP as Intensive "
                "Outpatient Program; intensive outpatient describes a type of "
                "service, not the meaning of OTP."
            )

        prompt = (
            "Use the context below to answer the question.\n\n"
            f"{context}\n\n"
            f"Question: {question.strip()}\n"
            "Answer:"
        )
        return system_prompt, prompt

    def build_prompt(self, question, retrieved_chunks):
        _, prompt = self.build(question, retrieved_chunks)
        return prompt


def build_prompt(question, retrieved_chunks):
    return PromptBuilder().build_prompt(question, retrieved_chunks)