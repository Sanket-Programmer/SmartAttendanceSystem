import os
import torch
import numpy as np
from PIL import Image
from facenet_pytorch import MTCNN, InceptionResnetV1

device = "cuda" if torch.cuda.is_available() else "cpu"

mtcnn = MTCNN(image_size=160, margin=20, device=device)
resnet = InceptionResnetV1(pretrained="vggface2").eval().to(device)

DATASET_PATH = "dataset"
OUTPUT_FILE = "face_embeddings.npz"

embeddings = []
names = []

print("📌 Encoding student faces...")

for student_id in os.listdir(DATASET_PATH):
    student_folder = os.path.join(DATASET_PATH, student_id)

    if not os.path.isdir(student_folder):
        continue

    for img_name in os.listdir(student_folder):
        img_path = os.path.join(student_folder, img_name)

        try:
            img = Image.open(img_path).convert("RGB")
        except:
            continue

        face = mtcnn(img)

        if face is None:
            print(f"❌ No face found in {img_path}")
            continue

        face = face.unsqueeze(0).to(device)

        with torch.no_grad():
            embedding = resnet(face).cpu().numpy()

        embeddings.append(embedding[0])
        names.append(student_id)

        print(f"✅ Encoded: {student_id} -> {img_name}")
        
embeddings = np.array(embeddings)
names = np.array(names)

np.savez(OUTPUT_FILE, embeddings=embeddings, names=names)

print("\n🎯 Encoding Complete!")
print("Total Encoded Faces:", len(names))
print("Saved file:", OUTPUT_FILE)