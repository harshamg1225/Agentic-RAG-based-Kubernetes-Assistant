import logfire
from unstructured.partition.auto import partition


def parse_office(file_path: str):
    """
    Parse office documents (.docs, .pptx) using the unstrctured library.
    unlike pdfs, these formats are strctured and lightweight, so they are proceede
    """

    with logfire.span("Office Document parsing", file_path=file_path):
        try:
            # unstrctured automatically detects if it's docx or pptx
            elements = partition(filename=file_path)
            full_text = "\n".join(el.text for el in elements)

            if not full_text.strip():
                logfire.warning(f" Unstrctured returned empty text for {file_path}")
            else:
                logfire.info(f"successfully parsed {len(full_text)} charcters")

            return full_text
        except Exception as e:
            logfire.error(f"office parse failed:{e}")
            raise e


# result = parse_office(
#     r"DATA\noisy_data\A Mathematical Theory of Communication (1948).pptx"
# )
# print(result)
