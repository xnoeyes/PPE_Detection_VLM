import os

# Original dataset class mapping from label files
old_to_new = {
    0: 0,   # person
    5: 1,   # face-mask-medical
    8: 2,   # glasses
    9: 3,   # gloves
    10: 4,  # helmet
    14: 5,  # shoes
    15: 6,  # safety-suit
    16: 7   # safety-vest
}

base_dir = "/home/sen/sen2025/ppe_project/datasets"  
subfolders = ["train/labels", "val/labels"]

for folder in subfolders:
    label_path = os.path.join(base_dir, folder)

    for file in os.listdir(label_path):
        if not file.endswith(".txt"):
            continue
        
        full_path = os.path.join(label_path, file)

        with open(full_path, "r") as f:
            lines = f.readlines()

        new_lines = []
        for line in lines:
            parts = line.strip().split()
            old_class = int(parts[0])

            if old_class not in old_to_new:
                print(f"[WARNING] Class {old_class} in {file} not in mapping, skipping line.")
                continue

            parts[0] = str(old_to_new[old_class])
            new_lines.append(" ".join(parts))

        with open(full_path, "w") as f:
            f.write("\n".join(new_lines))
