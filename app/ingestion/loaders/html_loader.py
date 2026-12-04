from bs4 import BeautifulSoup
import logfire


def parse_html(file_path: str):
    """
    parse HTML content using Beautifulsoup.
    cleans scrips , styles, and extract readable text for rag
    """

    with logfire.span(" HTML parsing", file_path=file_path):
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()

            soup = BeautifulSoup(content, "html.parser")

            # 1. Remove Junk (scripts,metadata)

            for script in soup(["script", "style", "meta", "noscript"]):
                script.decompose()

            # 2. Extract text
            text = soup.get_text(separator="\n")

            # 3 clean whitspace (collapse multiple newline)
            lines = (line.strip() for line in text.splitlines())

            chunks = (phrase.strip() for line in lines for phrase in line.split(" "))
            text_clean = "\n".join(chunk for chunk in chunks if chunk)
            return text_clean
        except Exception as e:
            logfire.error(f"HTML parse failed:{e}")
            raise e


# res = parse_html(
#     r"C:\Users\DELL\Desktop\kubertnees_rag\DATA\true_data\job_management.html"
# )

# print(res)
