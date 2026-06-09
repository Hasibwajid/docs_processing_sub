import json
from pathlib import Path
from pypdf import PdfReader


pdf_path = Path("data")


# keyword based classification, order matters since conditions are checked top to bottom
def classify_document(text):
    lower = text.lower()
    if "invoice" in lower and "company" in lower:
        return "Invoice"
    elif "experience" in lower and "email" in lower and "phone" in lower:
        return "Resume"
    elif "account number" in lower or ("billing date" in lower and "usage" in lower):
        return "Utility Bill"
    elif len(lower.strip()) < 100:
        return "Unclassifiable"
    else:
        return "Other"


# turns raw text lines like "Total Amount: $500" into a dict for easy field lookup
def parse_key_values(text):
    result = {}
    for line in text.splitlines():
        if ":" in line:
            key, _, value = line.partition(":")
            result[key.strip().lower()] = value.strip()
    return result


def _parse_float(value):
    if value is None:
        return None
    try:
        return float(value.replace("$", "").replace(",", "").strip())
    except ValueError:
        return value


def _parse_int(value):
    if value is None:
        return None
    try:
        # extract leading digits e.g. "5 years" -> 5
        import re
        match = re.match(r"(\d+)", value.strip())
        return int(match.group(1)) if match else value
    except (ValueError, AttributeError):
        return value


# returns only the fields relevant to each document type as per the assessment spec
def extract_fields(classification, text, data):
    if classification == "Invoice":
        return {
            "invoice_number": _first_line_after(text, "Invoice #"),
            "date": data.get("date"),
            "company": data.get("company"),
            "total_amount": _parse_float(data.get("total amount")),
        }
    elif classification == "Resume":
        return {
            "name": text.splitlines()[0].strip(),
            "email": data.get("email"),
            "phone": data.get("phone"),
            "experience_years": _parse_int(data.get("experience")),
        }
    elif classification == "Utility Bill":
        return {
            "account_number": data.get("account number"),
            "date": data.get("billing date"),
            "usage_kwh": data.get("usage"),
            "amount_due": _parse_float(data.get("amount due")),
        }
    else:
        return {}


# invoice number has no colon so parse_key_values misses it, handled separately
def _first_line_after(text, prefix):
    for line in text.splitlines():
        if line.startswith(prefix):
            return line.replace(prefix, "").strip()
    return None


if __name__ == "__main__":
    output = {}

    for pdf_file in sorted(pdf_path.glob("*.pdf")):
        print(f"Processing {pdf_file}...")
        try:
            reader = PdfReader(pdf_file)
            text = ""
            for page in reader.pages:
                text += page.extract_text() or ""

            classification = classify_document(text)
            data = parse_key_values(text)
            fields = extract_fields(classification, text, data)

            output[pdf_file.name] = {"class": classification, **fields}

        except Exception as e:
            print(f"Skipping corrupt/unreadable PDF {pdf_file.name}: {e}")
            output[pdf_file.name] = {"class": "Unclassifiable"}

    output_path = Path("output.json")
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False))
    print(f"\nSaved {len(output)} entries to {output_path}")
    print(json.dumps(output, indent=2))




