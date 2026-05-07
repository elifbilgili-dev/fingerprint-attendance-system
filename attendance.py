import cv2
import numpy as np
import pickle
import os
import random
from datetime import datetime
from tkinter import Tk, filedialog

class AttendanceSystem:
    def __init__(self, dataset_path="DB1"):
        self.dataset_path = dataset_path
        self.class_data = {}
        self.feature_templates = {}
        self.attendance = {}
        
        # SIFT
        self.sift = cv2.SIFT_create(nfeatures=0, nOctaveLayers=3, contrastThreshold=0.04, edgeThreshold=10)
        
        # FLANN matcher
        FLANN_INDEX_KDTREE = 1
        index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        search_params = dict(checks=50)
        self.flann = cv2.FlannBasedMatcher(index_params, search_params)
        
        # Eşik değeri - BU ÖNEMLİ!
        self.ACCEPTANCE_THRESHOLD = 15  # Minimum iyi eşleşme sayısı
        self.RATIO_TEST = 0.7  # Lowe's ratio

    def load_data(self):
        """Kaydedilmiş verileri yükle"""
        try:
            with open("class_data.pkl", "rb") as f:
                self.class_data = pickle.load(f)
            
            with open("feature_templates.pkl", "rb") as f:
                self.feature_templates = pickle.load(f)
            
            # Yoklama tablosu
            for pid, name in self.class_data.items():
                self.attendance[pid] = {
                    "name": name,
                    "status": "YOK",
                    "best_score": 0
                }
            
            print(f"✓ Sistem yüklendi: {len(self.class_data)} öğrenci sınıfta")
            print(f"✓ Template veritabanı: {sum(len(v) for v in self.feature_templates.values())} adet\n")
            return True
            
        except FileNotFoundError:
            print("HATA: Veri dosyası bulunamadı!")
            print("Önce 'python setup_and_train.py' çalıştırın\n")
            return False
        except Exception as e:
            print(f"HATA: {e}\n")
            return False

    def preprocess_image(self, img_path):
        """Test görüntüsünü işle"""
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        
        img = cv2.resize(img, (400, 400))
        img = cv2.GaussianBlur(img, (3, 3), 0)
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        img = clahe.apply(img)
        
        _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        img = cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel, iterations=1)
        
        return img

    def extract_features(self, img):
        """SIFT feature'larını çıkar"""
        if img is None:
            return None, None
        
        keypoints, descriptors = self.sift.detectAndCompute(img, None)
        
        if descriptors is None or len(keypoints) < 15:
            return None, None
            
        return keypoints, descriptors

    def match_fingerprint(self, test_descriptors):
        """Test parmak izini SINIFDAKI tüm kişilerle karşılaştır"""
        if test_descriptors is None:
            return {}
        
        match_scores = {}
        
        # Sadece sınıftaki kişilerle karşılaştır
        for pid in self.class_data.keys():
            if pid not in self.feature_templates:
                match_scores[pid] = 0
                continue
            
            templates = self.feature_templates[pid]
            best_match_count = 0
            
            # Her template ile test et
            for template in templates:
                template_desc = template['descriptors']
                
                try:
                    matches = self.flann.knnMatch(test_descriptors, template_desc, k=2)
                    
                    # Lowe's ratio test
                    good_matches = []
                    for match_pair in matches:
                        if len(match_pair) == 2:
                            m, n = match_pair
                            if m.distance < self.RATIO_TEST * n.distance:
                                good_matches.append(m)
                    
                    # İyi eşleşme sayısı
                    match_count = len(good_matches)
                    if match_count > best_match_count:
                        best_match_count = match_count
                
                except Exception:
                    continue
            
            match_scores[pid] = best_match_count
        
        return match_scores

    def select_image_manually(self):
        """Kullanıcıdan DB1 klasöründen görsel seçmesini iste"""
        print("\n" + "="*80)
        print("MANUEL GÖRSEL SEÇİMİ")
        print("="*80)
        print("Lütfen DB1 klasöründen bir parmak izi görseli seçin...")
        
        # Tkinter penceresi oluştur (gizli)
        root = Tk()
        root.withdraw()
        root.attributes('-topmost', True)
        
        # Dosya seçim penceresi
        file_path = filedialog.askopenfilename(
            title="Parmak İzi Görseli Seçin",
            initialdir=self.dataset_path,
            filetypes=[
                ("TIFF Images", "*.tif"),
                ("All Files", "*.*")
            ]
        )
        
        root.destroy()
        
        if not file_path:
            print("❌ Görsel seçilmedi, manuel yoklama iptal edildi.\n")
            return None
        
        # Dosya adından ID'yi çıkar (örn: 101_7.tif -> 101)
        filename = os.path.basename(file_path)
        try:
            test_pid = int(filename.split('_')[0])
            print(f"✓ Seçilen dosya: {filename}")
            print(f"✓ Test ID: {test_pid}\n")
            return file_path, test_pid
        except:
            print(f"❌ Geçersiz dosya adı formatı: {filename}")
            print("   Dosya adı format: ID_NUMARA.tif (örn: 101_7.tif)\n")
            return None

    def process_single_fingerprint(self, test_path, test_pid):
        """Tek bir parmak izini işle ve sonucu göster"""
        print("-"*80)
        
        # Test görüntüsünü işle
        test_img = self.preprocess_image(test_path)
        test_kp, test_desc = self.extract_features(test_img)
        
        if test_desc is None:
            print(f"❌ Feature çıkarılamadı!")
            print("-"*80 + "\n")
            return
        
        # Sınıftaki tüm kişilerle karşılaştır
        scores = self.match_fingerprint(test_desc)
        
        # Skorları sırala
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        top_match_pid, top_score = sorted_scores[0] if sorted_scores else (None, 0)
        
        # Test edilen kişi sınıfta mı?
        in_class = test_pid in self.class_data
        
        print(f"Test ID: {test_pid}")
        print(f"Keypoint sayısı: {len(test_kp)}")
        
        if in_class:
            print(f"ℹ️  Bu kişi sınıfta kayıtlı: {self.class_data[test_pid]}")
        else:
            print(f"ℹ️  Bu kişi sınıfta kayıtlı DEĞİL")
        
        # En iyi 5 eşleşmeyi göster
        print(f"\n📊 Sınıftaki öğrencilerle benzerlik skorları:")
        for rank, (pid, score) in enumerate(sorted_scores[:5], 1):
            name = self.class_data[pid]
            marker = "👉" if pid == test_pid else "  "
            print(f"   {rank}. {marker} ID {pid:3d} ({name:<20}): {score:3d} eşleşme")
        
        # Karar ver
        print()
        if in_class and top_score >= self.ACCEPTANCE_THRESHOLD:
            if top_match_pid == test_pid:
                # Doğru tanındı
                self.attendance[test_pid]["status"] = "VAR"
                self.attendance[test_pid]["best_score"] = top_score
                print(f"✅ KABUL: {self.class_data[test_pid]} - Skor: {top_score}")
            else:
                # Yanlış kişiye benzetildi
                wrong_name = self.class_data[top_match_pid]
                print(f"❌ RED: {wrong_name} ile karıştırıldı (Skor: {top_score})")
        elif in_class:
            # Düşük skor
            print(f"❌ RED: Çok düşük benzerlik skoru ({top_score} < {self.ACCEPTANCE_THRESHOLD})")
        else:
            # Sınıfta değil
            if top_score >= self.ACCEPTANCE_THRESHOLD:
                matched_name = self.class_data[top_match_pid]
                print(f"⚠️  Sınıf dışı kişi {matched_name}'e benzedi (Skor: {top_score})")
            else:
                print(f"ℹ️  Sınıf dışı kişi, düşük benzerlik (En yüksek: {top_score})")
        
        print("-"*80 + "\n")

    def manual_attendance(self):
        """Manuel yoklama modu"""
        print("="*80)
        print("MANUEL YOKLAMA MODU")
        print("="*80 + "\n")
        
        while True:
            result = self.select_image_manually()
            if result is None:
                break
            
            test_path, test_pid = result
            self.process_single_fingerprint(test_path, test_pid)
            
            # Devam etmek istiyor mu?
            choice = input("Başka bir görsel seçmek ister misiniz? (e/h): ").strip().lower()
            if choice != 'e':
                break
        
        print("\n" + "="*80)
        print("MANUEL YOKLAMA TAMAMLANDI")
        print("="*80 + "\n")

    def automatic_attendance(self):
        """Otomatik yoklama modu (mevcut sistem)"""
        print("="*80)
        print("OTOMATİK YOKLAMA MODU")
        print("="*80 + "\n")
        
        # 40 kişiden rastgele 25'ini seç (bunlar test edilecek kişiler)
        all_ids = (list(range(101, 111)) + list(range(201, 211)) + 
                   list(range(301, 311)) + list(range(401, 411)))
        
        test_people = random.sample(all_ids, 25)
        
        print(f"📋 Bugün {len(test_people)} kişi parmak izi taramasına geldi")
        print(f"📚 Sınıfta kayıtlı {len(self.class_data)} öğrenci var\n")
        print("-"*80)
        
        # Her test kişisi için
        for idx, test_pid in enumerate(test_people, 1):
            # Test görüntüsü (7 veya 8)
            test_num = random.choice([7, 8])
            test_path = os.path.join(self.dataset_path, f"{test_pid}_{test_num}.tif")
            
            if not os.path.exists(test_path):
                print(f"[{idx:2d}/25] ID {test_pid}: Test dosyası bulunamadı ❌")
                continue
            
            # Test görüntüsünü işle
            test_img = self.preprocess_image(test_path)
            test_kp, test_desc = self.extract_features(test_img)
            
            if test_desc is None:
                print(f"[{idx:2d}/25] ID {test_pid}: Feature çıkarılamadı ❌")
                continue
            
            # Sınıftaki tüm kişilerle karşılaştır
            scores = self.match_fingerprint(test_desc)
            
            # Skorları sırala
            sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            top_match_pid, top_score = sorted_scores[0] if sorted_scores else (None, 0)
            
            # Test edilen kişi sınıfta mı?
            in_class = test_pid in self.class_data
            
            print(f"\n[{idx:2d}/25] Test ID: {test_pid} | Dosya: {test_pid}_{test_num}.tif")
            print(f"        Keypoint sayısı: {len(test_kp)}")
            
            if in_class:
                print(f"        ℹ️  Bu kişi sınıfta kayıtlı: {self.class_data[test_pid]}")
            else:
                print(f"        ℹ️  Bu kişi sınıfta kayıtlı DEĞİL")
            
            # En iyi 5 eşleşmeyi göster
            print(f"\n        📊 Sınıftaki öğrencilerle benzerlik skorları:")
            for rank, (pid, score) in enumerate(sorted_scores[:5], 1):
                name = self.class_data[pid]
                marker = "👉" if pid == test_pid else "  "
                print(f"           {rank}. {marker} ID {pid:3d} ({name:<20}): {score:3d} eşleşme")
            
            # Karar ver
            if in_class and top_score >= self.ACCEPTANCE_THRESHOLD:
                if top_match_pid == test_pid:
                    # Doğru tanındı
                    self.attendance[test_pid]["status"] = "VAR"
                    self.attendance[test_pid]["best_score"] = top_score
                    print(f"\n        ✅ KABUL: {self.class_data[test_pid]} - Skor: {top_score}")
                else:
                    # Yanlış kişiye benzetildi
                    wrong_name = self.class_data[top_match_pid]
                    print(f"\n        ❌ RED: {wrong_name} ile karıştırıldı (Skor: {top_score})")
            elif in_class:
                # Düşük skor
                print(f"\n        ❌ RED: Çok düşük benzerlik skoru ({top_score} < {self.ACCEPTANCE_THRESHOLD})")
            else:
                # Sınıfta değil
                if top_score >= self.ACCEPTANCE_THRESHOLD:
                    matched_name = self.class_data[top_match_pid]
                    print(f"\n        ⚠️  Sınıf dışı kişi {matched_name}'e benzedi (Skor: {top_score})")
                else:
                    print(f"\n        ℹ️  Sınıf dışı kişi, düşük benzerlik (En yüksek: {top_score})")
            
            print("-"*80)
        
        print("\n" + "="*80)
        print("OTOMATİK YOKLAMA TAMAMLANDI")
        print("="*80 + "\n")

    def display_results(self):
        """Yoklama sonuçlarını göster"""
        print("\n" + "="*80)
        print(f"YOKLAMA RAPORU - {datetime.now().strftime('%d.%m.%Y %H:%M:%S')}")
        print("="*80)
        print(f"{'ID':<8} {'İsim':<25} {'Durum':<10} {'En İyi Skor':<15}")
        print("-"*80)
        
        present_count = 0
        absent_count = 0
        
        for pid, data in sorted(self.attendance.items()):
            status_symbol = "✅" if data["status"] == "VAR" else "❌"
            score_str = f"{data['best_score']}" if data['best_score'] > 0 else "-"
            
            print(f"{pid:<8} {data['name']:<25} {data['status']:<10} {score_str:<15} {status_symbol}")
            
            if data["status"] == "VAR":
                present_count += 1
            else:
                absent_count += 1
        
        print("-"*80)
        total = len(self.attendance)
        attendance_rate = (present_count / total) * 100 if total > 0 else 0
        
        print(f"\n📊 İSTATİSTİKLER:")
        print(f"   Toplam Öğrenci (Sınıf): {total}")
        print(f"   Gelen: {present_count}")
        print(f"   Gelmeyen: {absent_count}")
        print(f"   Devam Oranı: %{attendance_rate:.1f}")
        print("="*80 + "\n")

    def run(self):
        """Yoklama sistemini çalıştır"""
        print("\n" + "="*80)
        print("🎓 PARMAK İZİ YOKLAMA SİSTEMİ")
        print("="*80 + "\n")
        
        if not self.load_data():
            return
        
        # Kullanıcıya mod seçimi yap
        print("Yoklama modu seçin:")
        print("1. Otomatik Yoklama (25 rastgele kişi)")
        print("2. Manuel Yoklama (Dosya seçerek)")
        
        while True:
            choice = input("\nSeçiminiz (1/2): ").strip()
            if choice == "1":
                self.automatic_attendance()
                break
            elif choice == "2":
                self.manual_attendance()
                break
            else:
                print("Geçersiz seçim! Lütfen 1 veya 2 girin.")
        
        self.display_results()


if __name__ == "__main__":
    system = AttendanceSystem()
    system.run()