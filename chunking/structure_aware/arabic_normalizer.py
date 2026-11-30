
import re
import unicodedata


def normalize_arabic(text: str) -> str:
    """
    Normalisation légère pour la détection des marqueurs juridiques.
    Le texte original reste toujours conservé.
    """

    if not isinstance(text, str):
        return ""

    # Normalisation Unicode
    text = unicodedata.normalize("NFKC", text)

    # Suppression du Tatweel
    text = text.replace("\u0640", "")

    # Normalisation des variantes d'Alif
    text = re.sub(r"[إأآٱ]", "ا", text)

    # Espaces multiples
    text = re.sub(r"\s+", " ", text)

    return text.strip()


if __name__ == "__main__":

    examples = [
        "مـن حيث الشكل",
        "من   حيث   الشكل",
        "إجراءات التعقيب",
        "من حيث الأصل",
        "قررت المحكمة"
    ]

    print("ARABIC NORMALIZATION TEST")
    print("-" * 50)

    for example in examples:
        normalized = normalize_arabic(example)

        print("Original  :", example)
        print("Normalized:", normalized)
        print("-" * 50)
