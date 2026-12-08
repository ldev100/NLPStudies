import json
import re
from pathlib import Path
from collections import Counter
from typing import Set, List, Tuple, Dict, Any
from spellchecker import SpellChecker

ANAMNESIS_JSON_FILE = "anamnesis.json"
IGNORE_LIST_FILE = "ignore_list.txt"

class AnamnesisNoiseAuditor:

    def __init__(self):
        print("Initializing AnamnesisNoiseAuditor...")
        print("Loading Portuguese dictionary for spell checking...")
        self.spell = SpellChecker(language='pt')
        print("Dictionary loaded.")
        
        self.ignore_list = self._load_ignore_list(IGNORE_LIST_FILE)
        self.accent_typos_list = self._load_ignore_list("potential_typos_accent_only.txt")

        self.tokenizer_regex = re.compile(
            r"\d+(?:[.,]\d+)?[a-zA-Zº/%]+|[a-zA-Zá-úÁ-Ú?]+(?:'[a-zA-Zá-úÁ-Ú?]+)?|\d+[\.,]?\d*|[^\s]"
        )

        self.abbreviation_regex = re.compile(
            r"^(?!\d+%$)(?!\d+,?\d*%$)\d+[a-zA-Z]+$|^[a-zA-Z]{1,4}[-/:;,<>.]$|^[A-Z]{2,}$"
        )
        
        self.abbreviation_counter = Counter()
        self.typo_counter = Counter()
        self.misspelled_accent_counter = Counter()
        self.total_tokens = 0
        self.total_records = 0

        self.abbreviation_examples = {}
        self.typo_examples = {}
        self.misspelled_accent_examples = {}

        self.malformed_tokens = set()
        self._load_malformed_tokens()

    def _load_malformed_tokens(self):
        malformed_path = Path("malformed_tokens.json")
        if malformed_path.exists():
            try:
                with open(malformed_path, "r", encoding="utf-8") as f:
                    malformed_data = json.load(f)
                    self.malformed_tokens = set(malformed_data.get("tokens", {}).keys())
                print(f"Loaded {len(self.malformed_tokens):,} malformed tokens to exclude.")
            except Exception as e:
                print(f"Could not load malformed tokens: {e}")

    @staticmethod
    def _load_ignore_list(path) -> Set[str]:
        path = Path(path)
        if not path.exists():
            print(f"File {path} not found. Initializing empty set.")
            return set()

        with open(path, 'r', encoding='utf-8') as f:
            return {line.strip().lower() for line in f if line.strip()}

    def _extract_snippet(self, text: str, token: str, window: int = 20) -> str:
        """Extrai um trecho curto ao redor do token para economia de espaço e privacidade."""
        try:
            match = re.search(re.escape(token), text, re.IGNORECASE)
            if not match:
                return text[:window*2].replace("\n", " ") + "..."
            
            start = max(0, match.start() - window)
            end = min(len(text), match.end() + window)
            
            snippet = text[start:end].replace("\n", " ").strip()
            return f"...{snippet}..."
        except Exception:
            return f"[Context unavailable for: {token}]"

    def _tokenize(self, text: str) -> List[str]:
        return self.tokenizer_regex.findall(text)

    def _classify_token(self, token: str) -> Tuple[str, str]:
        token_lower = token.lower()
        if token_lower in self.ignore_list or token_lower in self.accent_typos_list:
            return None, None

        if re.match(r'''^(\d+([.,]\d+)?%[a-zA-Z]+|\d+([.,]\d+)?[a-zA-Z]+/$|\d+([.,]\d+)?/[a-zA-Z]+$|\d+([.,]\d+)?/$|\d+[A-Z]{2,}$)$''', token, re.VERBOSE):
            return "Potential Abbreviation", token
        
        if re.match(r'^\d+[\.,]?\d*%$', token):
            return None, None

        if self.abbreviation_regex.match(token) and len(token) < 5:
            if self.spell.unknown([token_lower]):
                return "Potential Abbreviation", token

        if len(token) == 5 and re.match(r'^[bcdfghjklmnpqrstvwxyzBCDFGHJKLMNPQRSTVWXYZ]{5}$', token):
            if self.spell.unknown([token_lower]):
                return "Potential Abbreviation", token

        KNOWN_ABBREV = {"otosc", "orosc", "nasosc", "mmiis", "mmiii", "mvfsra", "bilat"}
        if token_lower in KNOWN_ABBREV:
            return "Potential Abbreviation", token

        if (len(token) > 1 and not token.isnumeric() and 
            not re.match(r'^\d+[\.,]?\d*$', token) and 
            not re.match(r'^\d{1,2}/\d{1,2}(/\d{2,4})?$', token)):
            
            if self.spell.unknown([token_lower]):
                if len(token) < 5:
                    return "Potential Abbreviation", token
                elif token_lower not in self.malformed_tokens:
                    return "Potential Typo", token_lower
        
        return None, None

    def process_anamnesis_file(self, file_path):
        file_path = Path(file_path)
        if not file_path.exists():
            print(f"ERROR: File {file_path} not found.")
            return

        print(f"Processing {file_path}...")
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                all_records = json.load(f)
        except Exception as e:
            print(f"Error: {e}")
            return
            
        self.records_with_noise = 0
        self.noise_counts_per_record = []
        self.most_affected_index = None
        self.most_affected_count = 0

        for i, record in enumerate(all_records):
            self.total_records += 1
            if self.total_records % 1000 == 0:
                print(f"... processed {self.total_records:,} records")

            text = record.get("anamnesis_text", "")
            if not text or not isinstance(text, str):
                self.noise_counts_per_record.append(0)
                continue

            tokens = self._tokenize(text)
            self.total_tokens += len(tokens)
            
            noisy_in_this_record = 0
            found_noise = False

            for token in tokens:
                category, classified_token = self._classify_token(token)
                if not category:
                    continue
                
                found_noise = True
                noisy_in_this_record += 1

                if category == "Potential Abbreviation":
                    target_counter = self.abbreviation_counter
                    target_examples = self.abbreviation_examples
                elif category == "Potential Typo":
                    target_counter = self.typo_counter
                    target_examples = self.typo_examples
                else:
                    continue

                target_counter[classified_token] += 1
                if classified_token not in target_examples:
                    target_examples[classified_token] = [self._extract_snippet(text, token)]

            if found_noise:
                self.records_with_noise += 1
            
            self.noise_counts_per_record.append(noisy_in_this_record)
            if noisy_in_this_record > self.most_affected_count:
                self.most_affected_count = noisy_in_this_record
                self.most_affected_index = i

    def generate_summary_report(self):
        total_abbreviations = sum(self.abbreviation_counter.values())
        total_typos = sum(self.typo_counter.values())
        total_noisy_tokens = total_abbreviations + total_typos
        
        overall_noise_percentage = (total_noisy_tokens / self.total_tokens * 100) if self.total_tokens > 0 else 0

        def build_token_data(counter, examples):
            return {
                token: {"count": count, "snippets": examples.get(token, [])}
                for token, count in counter.items()
            }

        with open("potential_abbreviations.json", "w", encoding="utf-8") as f:
            json.dump({"total": total_abbreviations, "tokens": build_token_data(self.abbreviation_counter, self.abbreviation_examples)}, f, ensure_ascii=False, indent=2)

        with open("potential_typos.json", "w", encoding="utf-8") as f:
            json.dump({"total": total_typos, "tokens": build_token_data(self.typo_counter, self.typo_examples)}, f, ensure_ascii=False, indent=2)

        summary = {
            "metrics": {
                "total_records": self.total_records,
                "total_tokens": self.total_tokens,
                "noisy_tokens": total_noisy_tokens,
                "noise_percentage": round(overall_noise_percentage, 2),
                "records_with_noise": self.records_with_noise
            },
            "categories": {
                "abbreviations": {
                    "total": total_abbreviations,
                    "unique": len(self.abbreviation_counter),
                    "top_examples": build_token_data(dict(self.abbreviation_counter.most_common(10)), self.abbreviation_examples)
                },
                "typos": {
                    "total": total_typos,
                    "unique": len(self.typo_counter),
                    "top_examples": build_token_data(dict(self.typo_counter.most_common(10)), self.typo_examples)
                }
            }
        }

        with open("noise_report_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        print(f"\nAudit complete! Reports saved. Overall Noise: {overall_noise_percentage:.2f}%")

if __name__ == "__main__":
    auditor = AnamnesisNoiseAuditor()
    auditor.process_anamnesis_file(ANAMNESIS_JSON_FILE)
    auditor.generate_summary_report()