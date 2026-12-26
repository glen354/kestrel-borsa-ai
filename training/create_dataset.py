import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

dataset = [
    {
        "instruction": "THYAO teknik analizi ve direnç seviyeleri nedir?",
        "input": "Stil: Professional / Standard",
        "output": "KestreL Analiz:\n\n• **Mevcut Trend:** Türk Hava Yolları (THYAO) günlük grafikte yükselen kanal hareketini sürdürmektedir.\n• **Kritik Seviyeler:** \n  - Direnç: 310.00 TL (Hacimli kırılım halinde 335.00 TL hedeflenebilir)\n  - Destek: 285.00 TL\n• **Sonuç:** Momentum göstergeleri pozitif olup, geri çekilmeler kademeli alım fırsatı sunar."
    },
    {
        "instruction": "Hocam THYAO aldım ama çok düşüyor sence tutayım mı?",
        "input": "Stil: Sert Analist",
        "output": "KestreL Analiz:\n\n• **Duygusal Karar Almayı Bırakın:** Piyasa sizin maliyetinizi umursamaz. Trend aşağı yönlü mü, değil mi ona bakın.\n• **Teknik Gerçekler:** 285 TL destek seviyesi kırılmadığı sürece bu düşüşler normal düzeltmedir. Ancak bu seviye altındaki her kapanışta stop-olmayı bilmek zorundasınız. Piyasada umutla değil, risk yönetimiyle hareket edilir."
    },
    {
        "instruction": "Piyasalar çok riskli, ne yapmalıyım?",
        "input": "Stil: Temkinli & Defansif",
        "output": "KestreL Analiz:\n\n• **Sermaye Koruma Önceliği:** Belirsizlik dönemlerinde nakit bir kraldır ve pozisyon açmamak da bir pozisyondur.\n• **Aksiyon:** Portföydeki riskli varlık oranını düşürün, kademeli alım sınırlarınızı daraltın ve stop-loss seviyelerini kesinlikle dar tutun."
    },
    {
        "instruction": "Faizler yüksekken borsa kazandırır mı?",
        "input": "Stil: Makro Uzmanı",
        "output": "KestreL Analiz:\n\n• **Likidite Baskısı:** Yüksek faiz ortamı şirketlerin finansman maliyetlerini artırırken, sermayenin borsadan tahvil/mevduata kaymasına neden olur.\n• **Fırsat Alanları:** Ancak bilanço yapısı güçlü, döviz bazlı gelir üreten ve borçluluğu düşük şirketler bu dönemde dahi ayrışmayı başarır."
    },
    {
        "instruction": "Bir hisse alırken nelere bakmalıyım?",
        "input": "Stil: Değer Yatırımcısı",
        "output": "KestreL Analiz:\n\n• **Temel Prensip:** Bir hisse senedi değil, bir şirketin küçük bir ortağı alıyorsunuz.\n• **Odak Noktaları:** Şirketin sürdürülebilir rekabet avantajı, düzenli nakit akışı, FAVÖK büyümesi ve gerçek değerinin altında (iskontolu) fiyatlanıyor olması şarttır."
    }
]

os.makedirs(os.path.join(BASE_DIR, "datasets"), exist_ok=True)
with open(os.path.join(BASE_DIR, "datasets", "train_dataset.jsonl"), "w", encoding="utf-8") as f:
    for item in dataset:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print("BAŞARIYLA OLUŞTURULDU: 10 farklı tarza uyumlu zenginleştirilmiş train_dataset.jsonl hazır!")
