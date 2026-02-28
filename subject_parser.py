import os

def extract_subject_id(filename):
    """
    Extracts the unique Subject ID based on the filename structure.
    
    Rules:
    - Class 3 (Warning): filename like 'subject0-normal-drowsiness-1.mp4' -> ID: 'subject0'
      (String before the first hyphen)
      
    - Classes 0, 1, 2 (YawDD): filename like '1-FemaleNoGlasses-Normal.avi' -> ID: '1_Female'
      (ID number + Gender tag. ID alone is not unique across genders).
    """
    base_name = os.path.splitext(filename)[0]
    
    # Check for Class 3 pattern (starts with 'subject')
    if base_name.startswith("subject"):
        parts = base_name.split('-')
        if parts:
            return parts[0]
    
    # Check for Classes 0, 1, 2 pattern (starts with digits)
    parts = base_name.split('-')
    if len(parts) >= 2 and parts[0].isdigit():
        id_num = parts[0]
        gender_tag = parts[1]
        
        gender = "Unknown"
        if "Female" in gender_tag:
            gender = "Female"
        elif "Male" in gender_tag:
            gender = "Male"
            
        return f"{id_num}_{gender}"
        
    # Fallback/Error case
    return "Unknown_Subject"

if __name__ == "__main__":
    # Test cases
    test_files = [
        "subject0-normal-drowsiness-1.mp4",
        "subject12-littleDark-drowsiness-1.avi",
        "1-FemaleNoGlasses-Normal.avi",
        "1-MaleSunGlasses-Normal.avi",
        "25-MaleGlasses-Normal.avi"
    ]
    
    print(f"{'Filename':<40} | {'Subject ID'}")
    print("-" * 60)
    for f in test_files:
        print(f"{f:<40} | {extract_subject_id(f)}")
