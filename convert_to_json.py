import os
import re
import json
import pdfplumber

def run_jlpt_conversion(input_root="data", output_root="processed_data"):
    """
    Automated pipeline:
    1. Scans data/n4, data/n5, etc.
    2. Identifies level and type from folder and file names.
    3. Converts PDF tables to structured JSON.
    4. Saves to processed_data/N5/filename.json
    """
    
    # 1. Check if the input directory exists
    if not os.path.exists(input_root):
        print(f"Error: The folder '{input_root}' was not found.")
        return

    for root, dirs, files in os.walk(input_root):
        for file in files:
            if not file.lower().endswith(".pdf"):
                continue

            file_path = os.path.join(root, file)
            
            # 2. Extract Metadata from Path
            # This looks at the folder name (e.g., 'n5') and filename
            level_match = re.search(r'n[1-5]', (root + file).lower())
            level = level_match.group(0).upper() if level_match else "Unknown"
            
            category = "general"
            if "kanji" in file.lower(): category = "kanji"
            elif "grammar" in file.lower(): category = "grammar"
            elif "vocab" in file.lower(): category = "vocabulary"

            print(f"Processing: {file} (Level: {level}, Type: {category})")

            # 3. PDF Table Extraction
            processed_data = []
            try:
                with pdfplumber.open(file_path) as pdf:
                    for page in pdf.pages:
                        table = page.extract_table()
                        if not table: continue
                        
                        # Identify if first row is header
                        first_row_str = str(table[0]).lower()
                        start_idx = 1 if "kanji" in first_row_str or "meaning" in first_row_str else 0
                        
                        for row in table[start_idx:]:
                            if not row or not any(row): continue
                            
                            # Standardized entry structure
                            entry = {
                                "japanese": row[0].strip() if row[0] else "",
                                "reading_1": row[1].strip() if len(row) > 1 and row[1] else "",
                                "reading_2": row[2].strip() if len(row) > 2 and row[2] else "",
                                "meaning": row[3].strip() if len(row) > 3 and row[3] else "",
                                "examples": row[4].strip() if len(row) > 4 and row[4] else "",
                                "metadata": {
                                    "level": level,
                                    "category": category
                                }
                            }
                            processed_data.append(entry)
            except Exception as e:
                print(f"Failed to read {file}: {e}")
                continue

            # 4. Create Output Folder and Save
            save_dir = os.path.join(output_root, level)
            os.makedirs(save_dir, exist_ok=True)
            
            output_file = file.lower().replace(".pdf", ".json")
            save_path = os.path.join(save_dir, output_file)
            
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(processed_data, f, ensure_ascii=False, indent=4)
            
            print(f"--- Successfully saved {len(processed_data)} entries to {save_path}")

if __name__ == "__main__":
    # Ensure you have 'pip install pdfplumber' run before this
    run_jlpt_conversion()