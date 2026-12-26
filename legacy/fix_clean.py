import base64
import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 1. Read KestreL.png
png_b64 = ""
for fname in ["KestreL.png", "kestrel.png", "Kestrel.png"]:
    if os.path.exists(os.path.join(BASE_DIR, fname)):
        with open(os.path.join(BASE_DIR, fname), "rb") as f:
            png_b64 = base64.b64encode(f.read()).decode("utf-8")
        break

html_content = r'''<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>KestreL</title>
  <link rel="icon" type="image/png" href="data:image/png;base64,PNG_PLACEHOLDER" />
  <style>
    :root {
      --bg-main: #11141B;
      --bg-sidebar: #161A23;
      --bg-surface: #1C212C;
      --bg-surface-hover: #242A38;
      --border-subtle: rgba(255, 255, 255, 0.08);
      --text-primary: #ECEFF4;
      --text-secondary: #94A3B8;
      --gold: #C6A868;
      --gold-light: #EAD19A;
      --danger: #EF4444;
      --ai-gradient: linear-gradient(135deg, #C6A868 0%, #EAD19A 50%, #ECEFF4 100%);
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif; }
    body { background: var(--bg-main); color: var(--text-primary); height: 100vh; display: flex; overflow: hidden; }

    /* SOL MENÜ */
    .sidebar { width: 270px; background: var(--bg-sidebar); border-right: 1px solid var(--border-subtle); display: flex; flex-direction: column; padding: 18px 14px; flex-shrink: 0; }
    .brand { display: flex; align-items: center; gap: 12px; padding: 6px 8px 16px 8px; border-bottom: 1px solid var(--border-subtle); margin-bottom: 14px; }
    .brand img.logo-img { width: 40px; height: 40px; object-fit: contain; flex-shrink: 0; }
    .brand-title { font-size: 1.45rem; font-weight: 600; letter-spacing: 0.05em; color: var(--text-primary); line-height: 1; }
    .brand-title span { color: var(--gold); }
    .new-chat-btn { display: flex; align-items: center; gap: 10px; width: 100%; padding: 11px 14px; background: rgba(198, 168, 104, 0.12); border: 1px solid rgba(198, 168, 104, 0.32); color: var(--gold-light); border-radius: 12px; font-size: 0.92rem; font-weight: 500; cursor: pointer; transition: all 0.18s ease; margin-bottom: 16px; }
    .new-chat-btn:hover { background: rgba(198, 168, 104, 0.2); }
    .session-label { font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.06em; color: var(--text-secondary); padding: 0 8px 8px 8px; }
    .session-list { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 4px; }
    .session-item { position: relative; display: flex; align-items: center; justify-content: space-between; padding: 10px 12px; border-radius: 10px; cursor: pointer; color: var(--text-secondary); font-size: 0.88rem; }
    .session-item:hover, .session-item.active { background: var(--bg-surface); color: var(--text-primary); }
    .session-title { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 195px; }
    .dots-btn { opacity: 0; background: transparent; border: none; color: var(--text-secondary); cursor: pointer; padding: 2px 6px; border-radius: 6px; font-size: 1rem; }
    .session-item:hover .dots-btn { opacity: 1; }
    .dots-btn:hover { background: var(--bg-surface-hover); color: var(--text-primary); }
    .session-menu { position: fixed; background: #1E2430; border: 1px solid var(--border-subtle); border-radius: 10px; padding: 5px; z-index: 999; box-shadow: 0 10px 28px rgba(0,0,0,0.45); min-width: 155px; display: none; }
    .session-menu button { display: flex; align-items: center; gap: 8px; width: 100%; padding: 8px 10px; background: transparent; border: none; color: var(--text-primary); font-size: 0.84rem; border-radius: 7px; cursor: pointer; text-align: left; }
    .session-menu button:hover { background: var(--bg-surface-hover); }

    /* ANA SOHBET ALANI */
    .main-area { flex: 1; display: flex; flex-direction: column; height: 100vh; position: relative; background: radial-gradient(circle at 50% 0%, #181E2B 0%, var(--bg-main) 65%); }
    .chat-scroll { flex: 1; overflow-y: auto; padding: 36px 12% 24px 12%; display: flex; flex-direction: column; gap: 20px; }
    .empty-state { margin: auto; text-align: center; max-width: 540px; padding: 20px; }
    .empty-state h1 { font-size: 1.85rem; font-weight: 600; margin-bottom: 10px; letter-spacing: -0.02em; }
    .empty-state h1 span { color: var(--gold); }
    .empty-state p { color: var(--text-secondary); font-size: 0.96rem; line-height: 1.55; }
    .msg-row { display: flex; flex-direction: column; max-width: 820px; width: 100%; margin: 0 auto; }
    .msg-user { align-self: flex-end; background: #222938; border: 1px solid var(--border-subtle); padding: 12px 18px; border-radius: 18px 18px 4px 18px; font-size: 0.95rem; line-height: 1.55; max-width: 78%; }
    .msg-bot { align-self: flex-start; background: var(--bg-surface); border: 1px solid var(--border-subtle); padding: 18px 22px; border-radius: 18px 18px 18px 4px; font-size: 0.95rem; line-height: 1.65; width: 100%; }
    .msg-bot.system-notice { background: rgba(198, 168, 104, 0.08); border: 1px solid rgba(198, 168, 104, 0.25); border-left: 4px solid var(--gold); padding: 14px 20px; }
    .msg-bot strong { color: var(--gold-light); }

    /* GİRİŞ ALANI & PERSONA MENÜSÜ */
    .composer-wrap { padding: 14px 12% 24px 12%; background: linear-gradient(to top, var(--bg-main) 75%, transparent); }
    .attachment-bar { max-width: 820px; margin: 0 auto 8px auto; display: flex; gap: 8px; flex-wrap: wrap; }
    .att-chip { display: inline-flex; align-items: center; gap: 6px; background: var(--bg-surface); border: 1px solid rgba(198, 168, 104, 0.35); color: var(--gold-light); padding: 5px 11px; border-radius: 20px; font-size: 0.8rem; }
    .att-chip button { background: none; border: none; color: var(--text-secondary); cursor: pointer; }

    .composer-box { position: relative; max-width: 820px; margin: 0 auto; background: var(--bg-surface); border: 1px solid rgba(255, 255, 255, 0.12); border-radius: 26px; padding: 8px 12px; display: flex; align-items: center; gap: 10px; box-shadow: 0 8px 30px rgba(0, 0, 0, 0.35); }
    .composer-box:focus-within { border-color: rgba(198, 168, 104, 0.55); }

    .icon-btn { width: 38px; height: 38px; border-radius: 50%; border: none; background: transparent; color: var(--text-secondary); display: flex; align-items: center; justify-content: center; cursor: pointer; transition: all 0.15s; flex-shrink: 0; }
    .icon-btn:hover { background: var(--bg-surface-hover); color: var(--text-primary); }
    .send-btn { background: var(--gold); color: #11141B; }
    .send-btn:hover { background: var(--gold-light); }
    
    .persona-btn { color: var(--gold); transition: transform 0.2s, background 0.2s; }
    .persona-btn:hover { background: rgba(198, 168, 104, 0.15); transform: scale(1.05); }

    #promptInput { flex: 1; background: transparent; border: none; outline: none; color: var(--text-primary); font-size: 0.96rem; resize: none; max-height: 130px; line-height: 1.45; padding: 6px 4px; }
    #promptInput::placeholder { color: #64748B; }

    .plus-menu { position: absolute; bottom: 58px; left: 55px; background: #1E2430; border: 1px solid var(--border-subtle); border-radius: 14px; padding: 6px; display: none; flex-direction: column; min-width: 175px; z-index: 100; }
    .plus-menu.open { display: flex; }
    .plus-menu button { display: flex; align-items: center; gap: 10px; padding: 9px 12px; background: transparent; border: none; color: var(--text-primary); font-size: 0.88rem; border-radius: 9px; cursor: pointer; text-align: left; }
    .plus-menu button:hover { background: var(--bg-surface-hover); }

    /* LÜKS PERSONA / STİL MENÜSÜ (Kaydırma çubuğu gizlendi) */
    .style-menu { 
      position: absolute; bottom: 65px; left: 10px; background: rgba(22, 26, 35, 0.85); backdrop-filter: blur(12px); -webkit-backdrop-filter: blur(12px); border: 1px solid rgba(198, 168, 104, 0.4); border-radius: 16px; padding: 12px; display: none; flex-direction: column; width: 320px; max-height: 400px; overflow-y: auto; z-index: 200; box-shadow: 0 15px 40px rgba(0,0,0,0.6); 
      scrollbar-width: none; /* Firefox */
      -ms-overflow-style: none; /* IE ve Edge */
    }
    .style-menu::-webkit-scrollbar {
      display: none; /* Chrome, Safari ve Opera için kaydırma çubuğunu tamamen gizler */
    }

    .style-menu.open { display: flex; }
    .style-menu-header { font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--gold-light); margin-bottom: 8px; padding-left: 6px; font-weight: 600; display: flex; align-items: center; gap: 6px; }
    .style-item { display: flex; flex-direction: column; padding: 10px 12px; background: transparent; border: 1px solid transparent; border-radius: 10px; cursor: pointer; text-align: left; transition: all 0.2s; }
    .style-item:hover, .style-item.active { background: rgba(198, 168, 104, 0.1); border-color: rgba(198, 168, 104, 0.3); }
    .style-name { font-size: 0.92rem; color: var(--text-primary); font-weight: 600; margin-bottom: 4px; }
    .style-desc { font-size: 0.78rem; color: var(--text-secondary); line-height: 1.3; }

    .voice-bar { display: none; flex: 1; align-items: center; justify-content: space-between; padding: 0 10px; }
    .voice-bar.active { display: flex; }
    .wave-bars { display: flex; gap: 4px; height: 24px; align-items: center; }
    .wave-bars span { width: 3px; height: 6px; background: var(--gold); border-radius: 3px; transition: height 0.08s; }
  </style>
</head>
<body>

  <!-- Sol Menü -->
  <aside class="sidebar">
    <div class="brand">
      <img src="data:image/png;base64,PNG_PLACEHOLDER" class="logo-img" alt="Logo" />
      <div class="brand-title">Kestre<span>L</span></div>
    </div>
    <button class="new-chat-btn" onclick="createNewSession()">Yeni Analiz</button>
    <div class="session-label">Geçmiş</div>
    <div class="session-list" id="sessionList"></div>
  </aside>

  <!-- Ana Sohbet -->
  <main class="main-area">
    <div class="chat-scroll" id="chatScroll">
      <div class="empty-state">
        <h1><span>KestreL</span> ile piyasayı netleştirin.</h1>
        <p>Tarzını belirle, grafiğini yükle, piyasayı KestreL'e sor.</p>
      </div>
    </div>

    <div class="composer-wrap">
      <div class="attachment-bar" id="attachmentBar"></div>
      
      <div class="composer-box">
        
        <button class="icon-btn persona-btn" id="personaBtn" onclick="toggleStyleMenu(event)" title="KestreL'in Karakterini / Tarzını Değiştir">
          <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
            <path d="M12 2l2.4 7.6 7.6 2.4-7.6 2.4L12 22l-2.4-7.6-7.6-2.4 7.6-2.4L12 2z"/>
          </svg>
        </button>

        <div class="style-menu" id="styleMenu">
          <div class="style-menu-header">
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2l2.4 7.6 7.6 2.4-7.6 2.4L12 22l-2.4-7.6-7.6-2.4 7.6-2.4z"/></svg>
            KestreL Yapay Zeka Karakteri
          </div>
          <div id="styleList"></div>
        </div>

        <button class="icon-btn" onclick="togglePlusMenu(event)" title="Dosya Ekle"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg></button>
        
        <div class="plus-menu" id="plusMenu">
          <button onclick="document.getElementById('imageInput').click()">Fotoğraf Yükle</button>
          <button onclick="openLiveCamera()">Kamera (Canlı Çek)</button>
        </div>
        <input type="file" id="imageInput" accept="image/*" hidden onchange="handleFileSelect(this, 'image')" />

        <textarea id="promptInput" rows="1" placeholder="Hisse sor veya analiz iste..." onkeydown="handleKey(event)"></textarea>

        <div class="voice-bar" id="voiceBar">
          <span style="font-size:0.85rem; color:#EAD19A;">Dinleniyor...</span>
          <div class="wave-bars" id="waveBars"><span></span><span></span><span></span><span></span></div>
          <button onclick="cancelVoice()" style="background:none;border:none;color:#EF4444;cursor:pointer;">İptal</button>
        </div>

        <button class="icon-btn" onclick="toggleVoice()"><svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="23"/></svg></button>
        <button class="icon-btn send-btn" onclick="sendMessage()"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.3"><line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/></svg></button>
      </div>
    </div>
  </main>

  <script>
    const personas = [
      { id: 'p1', name: 'Professional / Standard', desc: 'Objektif, dengeli ve kurumsal finans dili.', msg: 'Profesyonel kurumsal analiz modundayım. Objektif ve net finansal verilerle hizmet vereceğim.' },
      { id: 'p2', name: 'Sert Analist', desc: 'Boş lafa yer yok, riskler ortada, rakamlar ne diyorsa o.', msg: 'Sert Analist moduna geçtim. Duygusallığa ve boş lafa yer yok. Rakamlar ne diyorsa onu duyacaksın.' },
      { id: 'p3', name: 'Temkinli & Defansif', desc: 'Sermayeyi korumak kâr etmekten önce gelir.', msg: 'Defansif moda geçildi. Piyasada ilk kural para kaybetmemektir. Riskleri en aza indiren stratejilerle ilerleyeceğiz.' },
      { id: 'p4', name: 'Makro Uzmanı', desc: 'Faizler, enflasyon ve jeopolitik risklerle büyük resmi çizer.', msg: 'Makroekonomik perspektife odaklandım. Merkez bankaları ve küresel likidite akışlarını baz alarak analiz üreteceğim.' },
      { id: 'p5', name: 'Değer Yatırımcısı (Buffett Tarzı)', desc: 'Bilançoya odaklanan, kısa vadeyi hiçe sayan sabırlı ton.', msg: 'Değer yatırımı mantalitesindeyim. Şirketlerin anlık fiyatlarına değil, içsel değerlerine ve nakit akışlarına odaklanacağım.' },
      { id: 'p6', name: 'Skalp & Momentumcu', desc: 'Hacme ve kırılımlara odaklanan trader.', msg: 'Momentum moduna geçildi. Kısa vadeli destek/direnç kırılımları ve hacim patlamaları radarımda olacak.' },
      { id: 'p7', name: 'Sorgulatan Eğitmen', desc: 'Doğrudan cevap vermek yerine düşündüren rehber.', msg: 'Eğitmen modundayım. Sadece balık vermeyecek, finansal hamlelerin arkasındaki mantığı sorgulamanı sağlayacağım.' },
      { id: 'p8', name: 'Kinci Realist', desc: 'Piyasaların acımasız olduğunu sert dille yüze vuran ton.', msg: 'Realist moda geçtim. Piyasanın küçük yatırımcıyı nasıl ezdiğini ve ham gerçekleri filtrelemeden aktaracağım.' },
      { id: 'p9', name: 'Kantitatif Analist', desc: 'İstatistik, varyans ve formüllere dayalı soğuk veri dili.', msg: 'Kantitatif analize geçildi. Tüm duygu ve haber akışı devreden çıkarıldı. Yalnızca istatistik, varyans ve rasyolara odaklanacağım.' },
      { id: 'p10', name: 'Teknoloji Vizyoneri', desc: 'Geleceğin trendlerine, yapay zekaya ve dönüşüme odaklanır.', msg: 'Vizyoner moda geçtim. Eski ekonomiyi bir kenara bırakıp, yapay zeka ve çip devriminin getirdiği disruptif fırsatları analiz edeceğim.' }
    ];

    let currentPersona = personas[0];
    
    function initPersonas() {
      const list = document.getElementById('styleList');
      list.innerHTML = personas.map(p => `
        <div class="style-item ${currentPersona.id === p.id ? 'active' : ''}" onclick="selectPersona('${p.id}')">
          <div class="style-name">${p.name}</div>
          <div class="style-desc">${p.desc}</div>
        </div>
      `).join('');
    }

    function toggleStyleMenu(e) {
      e.stopPropagation();
      document.getElementById('plusMenu').classList.remove('open');
      document.getElementById('styleMenu').classList.toggle('open');
    }

    function selectPersona(id) {
      const p = personas.find(x => x.id === id);
      if(!p) return;
      currentPersona = p;
      document.getElementById('styleMenu').classList.remove('open');
      initPersonas();
      
      if (!activeSessionId) createNewSession();
      const s = sessions.find(x => x.id === activeSessionId);
      
      const notifHtml = `⚙️ <strong>Karakter Güncellendi: [${p.name}]</strong><br><em>${p.msg}</em>`;
      s.messages.push({ role: 'assistant', text: notifHtml, isSystem: true });
      saveSessions();
      renderChat();
    }

    let sessions = JSON.parse(localStorage.getItem('kestrel_sessions') || '[]');
    let activeSessionId = null;

    function saveSessions() { localStorage.setItem('kestrel_sessions', JSON.stringify(sessions)); }
    function createNewSession() {
      const id = 's_' + Date.now();
      sessions.unshift({ id, title: 'Yeni Analiz', messages: [] });
      activeSessionId = id; saveSessions(); renderSidebar(); renderChat();
    }
    function renderSidebar() {}
    
    function formatMarkdown(text) {
      return text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>').replace(/\*(.*?)\*/g, '<em>$1</em>').replace(/\n/g, '<br>');
    }

    function renderChat() {
      const box = document.getElementById('chatScroll');
      const s = sessions.find(x => x.id === activeSessionId);
      if (!s || s.messages.length === 0) {
        box.innerHTML = `<div class="empty-state"><h1><span>KestreL</span> ile piyasayı netleştirin.</h1><p>Tarzını belirle, grafiğini yükle, sor.</p></div>`;
        return;
      }
      box.innerHTML = '';
      s.messages.forEach(m => {
        const row = document.createElement('div');
        row.className = 'msg-row';
        if (m.role === 'user') {
          row.innerHTML = `<div class="msg-user">${formatMarkdown(m.text)}</div>`;
        } else {
          const extraClass = m.isSystem ? 'system-notice' : '';
          row.innerHTML = `<div class="msg-bot ${extraClass}">${m.text.includes('<br>') ? m.text : formatMarkdown(m.text)}</div>`;
        }
        box.appendChild(row);
      });
      box.scrollTop = box.scrollHeight;
    }

    function togglePlusMenu(e) { e.stopPropagation(); document.getElementById('styleMenu').classList.remove('open'); document.getElementById('plusMenu').classList.toggle('open'); }
    
    document.addEventListener('click', () => {
      document.getElementById('plusMenu').classList.remove('open');
      document.getElementById('styleMenu').classList.remove('open');
    });

    function handleKey(e) { if(e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); } }
    
    async function sendMessage() {
      const text = document.getElementById('promptInput').value;
      if(!text) return;
      if (!activeSessionId) createNewSession();
      const s = sessions.find(x => x.id === activeSessionId);
      s.messages.push({ role: 'user', text: text });
      s.messages.push({ role: 'assistant', text: 'Analiz ediliyor...' });
      saveSessions(); renderChat();
      document.getElementById('promptInput').value = '';

      const fd = new FormData();
      fd.append('text', text);
      fd.append('persona', currentPersona.name);
      
      try {
        const res = await fetch('/api/chat', { method: 'POST', body: fd });
        const data = await res.json();
        s.messages.pop();
        s.messages.push({ role: 'assistant', text: data.reply });
      } catch (err) {
        s.messages.pop();
        s.messages.push({ role: 'assistant', text: 'Bağlantı koptu.' });
      }
      saveSessions(); renderChat();
    }

    initPersonas();
    if (sessions.length === 0) createNewSession();
    else { activeSessionId = sessions[0].id; renderSidebar(); renderChat(); }
  </script>
</body>
</html>
'''
final_html = html_content.replace("PNG_PLACEHOLDER", png_b64)
with open(os.path.join(BASE_DIR, "frontend_ui.html"), "w", encoding="utf-8") as f:
    f.write(final_html)
print("BAŞARILI: Stil menüsündeki kaydırma çubuğu gizlendi!")
