import cv2
import numpy as np
import os
import pickle
import random

class FingerprintSetup:
    def __init__(self, dataset_path="DB1"):
        self.dataset_path = dataset_path
        self.class_data = {}
        self.feature_templates = {}
        
        # SIFT detector
        self.sift = cv2.SIFT_create(nfeatures=0, nOctaveLayers=3, contrastThreshold=0.04, edgeThreshold=10)
        
        # 25 kişilik sınıf isimleri
        self.names = [
            "Berk Acar", "Merve Taş", "Kaan Yurt", "Oğuz Şen",
            "Nazlı Kurt", "Zeynep Şahin", "Defne Uzun", "Ahmet Yılmaz",
            "Deniz Koç", "Selin Arslan", "Barış Kılıç", "Ayşe Gürdal",
            "Can Aksoy", "Mustafa Çelik", "Kerem Doğan", "Burak Yıldız",
            "Mehmet Çoşkun", "Emre Aydın", "Sude Çetin", "Fatma Kaya",
            "Elif Öztürk", "Beyza Kara", "Ece Özkan", "Ali Demir",
            "Gizem Yıldırım"
        ]

    def create_class(self):
        """25 kişilik rastgele sınıf oluştur"""
        all_ids = (list(range(101, 111)) + list(range(201, 211)) + 
                   list(range(301, 311)) + list(range(401, 411)))
        
        selected_ids = random.sample(all_ids, 25)
        self.class_data = {pid: name for pid, name in zip(selected_ids, self.names)}
        
        print("\n" + "="*60)
        print("SINIF LİSTESİ (25 Öğrenci)")
        print("="*60)
        for pid, name in sorted(self.class_data.items()):
            print(f"ID: {pid:3d} -> {name}")
        print("="*60 + "\n")
        
        return selected_ids

    def preprocess_image(self, img_path):
        """Parmak izi görüntüsünü ön işle"""
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        
        # Boyutlandır
        img = cv2.resize(img, (400, 400))
        
        # Gaussian blur ile gürültü azalt
        img = cv2.GaussianBlur(img, (3, 3), 0)
        
        # CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        img = clahe.apply(img)
        
        # Binary threshold
        _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Morfolojik işlemler
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel, iterations=1)
        
        return img

    def augment_image(self, img):
        """Görüntü augmentasyonu - rotation, zoom, noise"""
        augmented = []
        
        # Orijinal
        augmented.append(img)
        
        h, w = img.shape
        center = (w // 2, h // 2)
        
        # Rotasyon (-10, -5, 5, 10 derece)
        for angle in [-10, -5, 5, 10]:
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            augmented.append(rotated)
        
        # Zoom (0.9x, 1.1x)
        for scale in [0.9, 1.1]:
            M = cv2.getRotationMatrix2D(center, 0, scale)
            zoomed = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            augmented.append(zoomed)
        
        # Hafif noise
        for _ in range(2):
            noisy = img.copy()
            noise = np.random.normal(0, 5, img.shape).astype(np.uint8)
            noisy = cv2.add(noisy, noise)
            augmented.append(noisy)
        
        # Brightness adjustment
        for beta in [-15, 15]:
            bright = cv2.convertScaleAbs(img, alpha=1.0, beta=beta)
            augmented.append(bright)
        
        return augmented

    def extract_features(self, img):
        """SIFT feature'larını çıkar"""
        if img is None:
            return None, None
        
        keypoints, descriptors = self.sift.detectAndCompute(img, None)
        
        if descriptors is None or len(keypoints) < 15:
            return None, None
            
        return keypoints, descriptors

    def load_training_templates(self, selected_ids):
        """Her kişi için ilk 6 görüntüyü augmentation ile eğit"""
        print("\nEğitim verileri yükleniyor ve augmentation yapılıyor...")
        print("Her görüntü için 11 varyasyon oluşturulacak (rotation, zoom, noise, brightness)")
        print("-"*60)
        
        successful = 0
        failed = 0
        
        for pid in selected_ids:
            person_features = []
            
            # İlk 6 görüntü eğitim için
            for img_num in range(1, 7):
                img_path = os.path.join(self.dataset_path, f"{pid}_{img_num}.tif")
                
                if not os.path.exists(img_path):
                    continue
                
                # Görüntüyü işle
                img = self.preprocess_image(img_path)
                if img is None:
                    continue
                
                # Augmentation yap
                augmented_images = self.augment_image(img)
                
                # Her augmented görüntüden feature çıkar
                for aug_idx, aug_img in enumerate(augmented_images):
                    kp, desc = self.extract_features(aug_img)
                    if desc is not None and len(kp) >= 15:
                        person_features.append({
                            'descriptors': desc,
                            'num_keypoints': len(kp),
                            'img_num': img_num,
                            'aug_type': aug_idx
                        })
            
            if len(person_features) >= 20:  # En az 20 başarılı template
                self.feature_templates[pid] = person_features
                successful += 1
                print(f"✓ ID {pid} ({self.class_data[pid]:<20}): {len(person_features):3d} template")
            else:
                failed += 1
                print(f"✗ ID {pid}: Yetersiz veri ({len(person_features)} template)")
        
        print(f"\n{'='*60}")
        print(f"Başarılı: {successful} kişi | Başarısız: {failed} kişi")
        print(f"Toplam Template: {sum(len(v) for v in self.feature_templates.values())}")
        print(f"{'='*60}\n")

    def save_data(self):
        """Tüm verileri kaydet"""
        print("Veriler kaydediliyor...")
        
        with open("class_data.pkl", "wb") as f:
            pickle.dump(self.class_data, f)
        
        with open("feature_templates.pkl", "wb") as f:
            pickle.dump(self.feature_templates, f)
        
        print("✓ class_data.pkl kaydedildi")
        print("✓ feature_templates.pkl kaydedildi\n")

    def run(self):
        """Ana çalıştırma fonksiyonu"""
        print("\n" + "="*60)
        print("PARMAK İZİ YOKLAMA SİSTEMİ - VERİ HAZIRLAMA")
        print("="*60)
        
        selected_ids = self.create_class()
        self.load_training_templates(selected_ids)
        self.save_data()
        
        print("="*60)
        print("SİSTEM HAZIR! Şimdi 'python attendance.py' çalıştırın")
        print("="*60 + "\n")


if __name__ == "__main__":
    setup = FingerprintSetup()
    setup.run()