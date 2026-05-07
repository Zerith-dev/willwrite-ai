from flask import Flask, request, jsonify
import requests
import textwrap
import os
import time
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

API_KEY = os.getenv("GROQ_API_KEY")
if not API_KEY:
    raise ValueError("GROQ_API_KEY belum di-set di file .env")

API_URL = "https://api.groq.com/openai/v1/chat/completions"
MAX_INPUT_LENGTH = 3000

MODELS = {
    "llama-3.1-8b-instant": "Llama 3.1 8B (Cepat & Ringan)",
    "llama-3.3-70b-versatile": "Llama 3.3 70B (Paling Pintar)"
}

def query(prompt: str, model: str = "llama-3.1-8b-instant", retries: int = 3) -> str:
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }
    
    data = {
        "model": model,
        "messages": [
            {
                "role": "system", 
                "content": "Kamu adalah AI asisten pemroses teks profesional. Patuhi instruksi dengan ketat. Jangan berbasa-basi. Jangan tambahkan kata pengantar atau penutup. Berikan output langsung sesuai permintaan."
            },
            {"role": "user", "content": prompt}
        ],
        "max_tokens": 2048,
        "temperature": 0.3
    }

    for attempt in range(retries):
        try:
            response = requests.post(API_URL, headers=headers, json=data, timeout=30)
            
            if response.status_code == 429:
                wait = (2 ** attempt) + 1
                time.sleep(wait)
                continue

            if response.status_code != 200:
                error_detail = response.json().get('error', {}).get('message', 'Unknown error')
                if attempt == retries - 1:
                    return f"API Error ({response.status_code}): {error_detail}"
                continue

            result = response.json()
            text = result["choices"][0]["message"]["content"].strip()
            text = text.replace("[⚠️ Output diperpanjang otomatis]", "").strip()
            return text

        except requests.exceptions.RequestException as e:
            if attempt == retries - 1:
                return f"Network Error: {str(e)}"
            time.sleep(2 ** attempt)
        except Exception as e:
            if attempt == retries - 1:
                return f"Unexpected Error: {str(e)}"
            time.sleep(1)
    return "Gagal setelah beberapa percobaan."

def split_text(text: str, max_length: int = MAX_INPUT_LENGTH):
    paragraphs = text.split("\n\n")
    parts = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) + 2 > max_length:
            if current:
                parts.append(current.strip())
            current = para
        else:
            current += "\n\n" + para if current else para
    if current:
        parts.append(current.strip())
    
    final_parts = []
    for part in parts:
        if len(part) > max_length:
            final_parts.extend(textwrap.wrap(part, max_length, break_long_words=False))
        else:
            final_parts.append(part)
    return final_parts

def build_prompt(mode: str, text: str) -> str:
    prompts = {
        "summary": f"Buat ringkasan yang jelas dan terstruktur dari teks berikut. Gunakan format ini:\n**Judul:**\n**Ringkasan:**\n**Poin Penting:**\n**Kesimpulan:**\n\nTeks Input:\n\"\"\"{text}\"\"\"",
        "translate": f"Tugasmu HANYA menerjemahkan teks berikut ke dalam Bahasa Inggris yang natural dan formal. JANGAN tambahkan penjelasan apapun. BERIKAN HANYA HASIL TERJEMAHANNYA SAJA.\n\nTeks Input:\n\"\"\"{text}\"\"\"",
        "paraphrase": f"Parafrase atau tulis ulang teks berikut agar lebih elegan dan mengalir tanpa mengubah maknanya. Berikan langsung hasil parafrasenya.\n\nTeks Input:\n\"\"\"{text}\"\"\"",
        "grammar": f"Perbaiki tata bahasa, ejaan (EYD), dan struktur kalimat dari teks berikut agar sempurna. Berikan langsung hasil perbaikannya.\n\nTeks Input:\n\"\"\"{text}\"\"\"",
        "keywords": f"Ekstrak 5-10 kata kunci (keywords) paling relevan dari teks berikut dalam bentuk bullet points.\n\nTeks Input:\n\"\"\"{text}\"\"\"",
        "title": f"Buat 3 rekomendasi judul yang profesional, menarik, dan click-worthy berdasarkan teks berikut.\n\nTeks Input:\n\"\"\"{text}\"\"\"",
        "description": f"Tulis deskripsi singkat (meta description) 1-2 kalimat yang merangkum isi teks berikut untuk menarik perhatian pembaca.\n\nTeks Input:\n\"\"\"{text}\"\"\"",
        "sentiment": f"Analisis sentimen dari teks ini (Positif, Negatif, atau Netral) dan berikan satu kalimat alasan pendukung.\n\nTeks Input:\n\"\"\"{text}\"\"\"",
        "question": f"Buat 5 pertanyaan berkualitas tinggi (berbentuk essay) berdasarkan informasi dalam teks berikut.\n\nTeks Input:\n\"\"\"{text}\"\"\"",
        "answer": f"Jawab pertanyaan atau laksanakan instruksi berikut dengan detail, akurat, dan komprehensif.\n\nInstruksi/Pertanyaan:\n\"\"\"{text}\"\"\"",
        "eli5": f"Jelaskan teks atau konsep berikut dengan bahasa yang SANGAT sederhana, bayangkan kamu menjelaskannya kepada anak berusia 10 tahun.\n\nTeks Input:\n\"\"\"{text}\"\"\"",
        "email": f"Buat draf email yang profesional, sopan, dan siap dikirim berdasarkan instruksi atau teks berikut.\n\nTeks Input:\n\"\"\"{text}\"\"\"",
        "caption": f"Buat 2 pilihan caption media sosial yang menarik, interaktif (engaging), dan relevan berdasarkan teks berikut.\n\nTeks Input:\n\"\"\"{text}\"\"\"",
        "ideas": f"Lakukan brainstorming dan berikan 5 ide kreatif, inovatif, serta out-of-the-box terkait topik berikut.\n\nTopik:\n\"\"\"{text}\"\"\"",
        "analogy": f"Buat satu analogi atau perumpamaan benda sehari-hari yang sangat mudah dipahami untuk menjelaskan inti teks berikut.\n\nTeks Input:\n\"\"\"{text}\"\"\"",
        "formal": f"Ubah gaya bahasa dari teks berikut menjadi sangat formal, baku, dan cocok untuk lingkungan profesional.\n\nTeks Input:\n\"\"\"{text}\"\"\"",
        "cta": f"Buat 3 pilihan Call-to-Action (CTA) yang kuat dan persuasif berdasarkan isi teks berikut.\n\nTeks Input:\n\"\"\"{text}\"\"\"",
        "hashtags": f"Berikan 15 hashtag yang sangat relevan dan siap di-copy berdasarkan isi teks berikut.\n\nTeks Input:\n\"\"\"{text}\"\"\"",
        "procon": f"Berikan analisis objektif dengan menjabarkan Pro (Kelebihan) dan Kontra (Kekurangan) terkait topik pada teks berikut.\n\nTeks Input:\n\"\"\"{text}\"\"\"",
        "tldr": f"Ringkas inti dari teks berikut HANYA dalam satu kalimat yang sangat padat (TL;DR).\n\nTeks Input:\n\"\"\"{text}\"\"\"",
    }
    return prompts.get(mode, f"Proses teks ini: {text}")

def refine_output(mode: str, text: str) -> str:
    if mode in ["summary", "translate"]:
        prompt = f"Gabungkan semua bagian teks berikut menjadi satu kesatuan yang rapi, mengalir, dan tidak ada pengulangan kata.\nTeks:\n{text}"
        return query(prompt)
    return text

@app.route("/")
def home():
    return r'''
<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Text Studio Pro</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.0/css/all.min.css">
    <script src="https://cdn.jsdelivr.net/npm/sweetalert2@11"></script>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        
        body { 
            font-family: 'Inter', sans-serif; 
            background-color: #020617;
        }
        
        ::-webkit-scrollbar { width: 8px; height: 8px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: #334155; border-radius: 10px; }
        ::-webkit-scrollbar-thumb:hover { background: #475569; }

        .result-text { font-family: 'Inter', sans-serif; white-space: pre-wrap; }
        
        .glow-button:hover {
            box-shadow: 0 0 20px -5px rgba(99, 102, 241, 0.5);
            transform: translateY(-1px);
        }
        
        .glass-panel {
            background: rgba(30, 41, 59, 0.4);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(255, 255, 255, 0.05);
        }
    </style>
</head>
<body class="text-slate-200 antialiased selection:bg-indigo-500/30 min-h-screen flex flex-col relative overflow-x-hidden">
    
    <div class="fixed inset-0 z-[-1] pointer-events-none">
        <div class="absolute top-[-10%] left-[-10%] w-[40%] h-[40%] bg-indigo-600/20 rounded-full blur-[120px]"></div>
        <div class="absolute bottom-[-10%] right-[-10%] w-[40%] h-[40%] bg-purple-600/10 rounded-full blur-[120px]"></div>
    </div>

    <div class="max-w-7xl mx-auto p-4 md:p-8 w-full flex-grow">
        <header class="flex flex-col md:flex-row justify-between items-start md:items-center mb-10 gap-4">
            <div>
                <h1 class="text-3xl md:text-4xl font-bold tracking-tight text-white flex items-center gap-3">
                    <i class="fa-solid fa-sparkles text-indigo-500"></i> Yunk.AI
                    <span class="text-xs font-semibold px-2.5 py-1 bg-indigo-500/10 text-indigo-400 rounded-full border border-indigo-500/20 tracking-wide uppercase">Pro</span>
                </h1>
                <p class="text-sm text-slate-400 mt-2">Ubah teks panjang jadi insight dalam hitungan detik.

                </p>
                <p class="text-sm text-slate-400 mt-2">Dari ringkasan, translate, sampai ide kreatif—semua dikerjakan AI dengan hasil cepat, rapi, dan siap pakai.
                </p>
            </div>
        </header>

        <div class="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            
            <div class="lg:col-span-7 space-y-6">
                <form id="aiForm" class="glass-panel rounded-3xl p-6 shadow-2xl">
                    <div class="grid grid-cols-1 md:grid-cols-2 gap-4 mb-6">
                        <div class="space-y-1.5">
                            <label class="text-xs font-semibold text-slate-400 uppercase tracking-wider">AI Model</label>
                            <div class="relative">
                                <select id="modelSelect" class="w-full appearance-none bg-slate-900/50 border border-slate-700/50 rounded-xl px-4 py-3 text-sm text-slate-200 focus:outline-none focus:ring-2 focus:ring-indigo-500/50 focus:border-indigo-500 transition-all cursor-pointer">
                                    <option value="llama-3.1-8b-instant">⚡ Llama 3.1 8B (Fast)</option>
                                    <option value="llama-3.3-70b-versatile">🧠 Llama 3.3 70B (Smart)</option>
                                </select>
                                <i class="fas fa-chevron-down absolute right-4 top-1/2 -translate-y-1/2 text-slate-500 pointer-events-none text-xs"></i>
                            </div>
                        </div>
                        <div class="space-y-1.5">
                            <label class="text-xs font-semibold text-slate-400 uppercase tracking-wider">Task / Mode</label>
                            <div class="relative">
                                <select id="modeSelect" class="w-full appearance-none bg-slate-900/50 border border-slate-700/50 rounded-xl px-4 py-3 text-sm text-slate-200 focus:outline-none focus:ring-2 focus:ring-indigo-500/50 focus:border-indigo-500 transition-all cursor-pointer">
                                    <option value="summary">📝 Ringkasan</option>
                                    <option value="translate">🌐 Translate Inggris</option>
                                    <option value="paraphrase">🔄 Parafrase</option>
                                    <option value="grammar">✅ Perbaiki Grammar</option>
                                    <option value="keywords">🔑 Keyword</option>
                                    <option value="title">📰 Judul</option>
                                    <option value="description">📄 Deskripsi</option>
                                    <option value="sentiment">💭 Sentimen</option>
                                    <option value="question">❓ Buat Soal</option>
                                    <option value="answer">💡 Jawaban</option>
                                    <option value="eli5">👶 Penjelasan Sederhana</option>
                                    <option value="email">✉️ Email</option>
                                    <option value="caption">📸 Caption</option>
                                    <option value="ideas">💭 Ide</option>
                                    <option value="analogy">🔍 Analogi</option>
                                    <option value="formal">👔 Ubah Jadi Formal</option>
                                    <option value="cta">📢 Buat CTA</option>
                                    <option value="hashtags">#️⃣ Buat Hashtag</option>
                                    <option value="procon">⚖️ Pro & Kontra</option>
                                    <option value="tldr">⚡ TL;DR</option>
                                </select>
                                <i class="fas fa-chevron-down absolute right-4 top-1/2 -translate-y-1/2 text-slate-500 pointer-events-none text-xs"></i>
                            </div>
                        </div>
                    </div>

                    <div class="space-y-2">
                        <div class="flex justify-between items-end mb-1">
                            <label class="text-xs font-semibold text-slate-400 uppercase tracking-wider">Input Text</label>
                            <div class="text-xs space-x-2">
                                <span id="charWarning" class="text-rose-400 hidden animate-pulse font-medium">⚠️ Max Limit Reached</span>
                                <span id="charCount" class="text-slate-500 font-mono">0 / 3000</span>
                            </div>
                        </div>
                        <div class="relative group">
                            <textarea id="textInput" rows="12" 
                                class="w-full bg-slate-900/50 border border-slate-700/50 rounded-2xl p-5 text-slate-200 placeholder-slate-600 focus:outline-none focus:ring-2 focus:ring-indigo-500/50 focus:border-indigo-500 transition-all resize-none leading-relaxed"
                                placeholder="Tulis atau paste teks di sini..."></textarea>
                        </div>
                    </div>

                    <button type="submit" 
                            class="glow-button mt-6 w-full py-4 bg-gradient-to-r from-indigo-500 to-purple-600 rounded-xl font-semibold text-white flex items-center justify-center gap-2 transition-all duration-300">
                        <i class="fas fa-magic text-sm"></i>
                        <span>Generate Result</span>
                    </button>
                </form>
            </div>

            <div class="lg:col-span-5 flex flex-col h-full min-h-[500px]">
                <div id="resultPanel" class="glass-panel rounded-3xl p-1 shadow-2xl flex-grow flex flex-col overflow-hidden transition-all duration-500 ease-in-out border border-white/5 opacity-50 grayscale pointer-events-none">
                    
                    <div class="flex justify-between items-center px-5 py-4 border-b border-white/5 bg-white/[0.02]">
                        <h3 class="text-sm font-semibold text-slate-300 flex items-center gap-2">
                            <i class="fas fa-terminal text-indigo-400"></i> Output
                        </h3>
                        <div id="outputActions" class="flex gap-2 opacity-0 transition-opacity duration-300">
                            <button onclick="copyResult()" class="w-8 h-8 flex items-center justify-center rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 transition-colors tooltip" title="Copy to clipboard">
                                <i class="fas fa-copy text-xs"></i>
                            </button>
                            <button onclick="downloadResult()" class="w-8 h-8 flex items-center justify-center rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 transition-colors tooltip" title="Download TXT">
                                <i class="fas fa-download text-xs"></i>
                            </button>
                        </div>
                    </div>

                    <div class="relative flex-grow p-6 overflow-y-auto" id="outputScrollArea">
                        <div id="initialState" class="absolute inset-0 flex flex-col items-center justify-center text-slate-500">
                            <i class="fa-solid fa-layer-group text-4xl mb-4 opacity-20"></i>
                            <p class="text-sm text-center px-4">Hasil AI akan muncul di sini.</p>
                        </div>

                        <div id="loading" class="hidden absolute inset-0 flex flex-col items-center justify-center bg-[#0f172a]/80 backdrop-blur-sm z-10 rounded-b-3xl">
                            <div class="relative w-16 h-16 flex items-center justify-center mb-4">
                                <div class="absolute inset-0 border-4 border-indigo-500/20 border-t-indigo-500 rounded-full animate-spin"></div>
                                <div class="absolute inset-2 border-4 border-purple-500/20 border-b-purple-500 rounded-full animate-spin-reverse" style="animation-direction: reverse;"></div>
                                <i class="fas fa-sparkles text-indigo-400 animate-pulse text-sm"></i>
                            </div>
                            <p class="text-sm text-indigo-300 font-medium tracking-wide animate-pulse">Memproses...</p>
                        </div>
                        
                        <div id="resultContent" class="hidden h-full">
                            <div id="resultText" class="result-text text-slate-200 leading-relaxed text-[15px]"></div>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <div class="mt-16 mb-8">
            <h3 class="text-sm font-semibold text-slate-400 uppercase tracking-wider mb-6 flex items-center gap-2">
                <i class="fas fa-clock-rotate-left"></i> Riwayat Aktivitas
            </h3>
            <div id="historyList" class="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
            </div>
        </div>
    </div>

    <script>
        const MAX_INPUT_LENGTH = 3000;

        const MIN_CHARS_RULES = {
            "summary": 100, "tldr": 100, "procon": 100, "description": 50, "question": 50,
            "translate": 3, "grammar": 10, "keywords": 20, "title": 10, "eli5": 20, 
            "analogy": 20, "formal": 10, "ideas": 5, "answer": 5
        };

        let historyData = [];
        try {
            const savedData = localStorage.getItem('yunkAiHistory');
            if (savedData) historyData = JSON.parse(savedData);
        } catch (error) {
            historyData = [];
        }

        const MODEL_NAMES = {
            "llama-3.1-8b-instant": "Llama 8B",
            "llama-3.3-70b-versatile": "Llama 3.3 70B"
        };

        function renderHistory() {
            const container = document.getElementById('historyList');
            if (!container) return;
            container.innerHTML = '';
            
            if(historyData.length === 0) {
                container.innerHTML = `<div class="col-span-full text-center text-sm text-slate-600 py-8">Belum ada riwayat.</div>`;
                return;
            }

            historyData.forEach(item => {
                const div = document.createElement('div');
                div.className = 'glass-panel rounded-2xl p-5 cursor-pointer hover:bg-slate-800/50 hover:border-indigo-500/30 transition-all duration-300 group';
                div.innerHTML = `
                    <div class="flex justify-between items-start mb-2">
                        <span class="text-[10px] font-bold uppercase tracking-wider text-indigo-400 bg-indigo-500/10 px-2 py-1 rounded">${item.mode.toUpperCase()}</span>
                        <span class="text-[10px] text-slate-500 flex items-center gap-1"><i class="fas fa-microchip"></i> ${item.model}</span>
                    </div>
                    <div class="text-sm line-clamp-2 mt-3 text-slate-300 group-hover:text-white transition-colors">${item.text.replace(/</g, "&lt;").replace(/>/g, "&gt;")}</div>
                    <div class="text-[10px] text-slate-600 mt-4 flex items-center gap-1"><i class="far fa-clock"></i> ${new Date(item.timestamp).toLocaleString('id-ID')}</div>
                `;
                div.onclick = () => {
                    document.getElementById('textInput').value = item.text;
                    document.getElementById('modeSelect').value = item.rawMode || 'summary';
                    updateCharCount();
                    window.scrollTo({ top: 0, behavior: 'smooth' });
                };
                container.appendChild(div);
            });
        }

        function addToHistory(resultText, mode, model, originalText) {
            historyData.unshift({
                text: originalText,
                result: resultText,
                mode: document.getElementById('modeSelect').options[document.getElementById('modeSelect').selectedIndex].text,
                rawMode: mode,
                model: MODEL_NAMES[model] || model,
                timestamp: Date.now()
            });
            if (historyData.length > 6) historyData.pop();
            localStorage.setItem('yunkAiHistory', JSON.stringify(historyData));
            renderHistory();
        }

        function updateCharCount() {
            const textarea = document.getElementById('textInput');
            const countEl = document.getElementById('charCount');
            const warningEl = document.getElementById('charWarning');
            if (!textarea || !countEl) return;
            
            const count = textarea.value.length;
            countEl.textContent = `${count} / ${MAX_INPUT_LENGTH}`;
            
            if (count > MAX_INPUT_LENGTH) {
                warningEl.classList.remove('hidden');
                countEl.classList.replace('text-slate-500', 'text-rose-500');
                textarea.classList.add('border-rose-500/50', 'focus:border-rose-500', 'focus:ring-rose-500/50');
            } else {
                warningEl.classList.add('hidden');
                countEl.classList.replace('text-rose-500', 'text-slate-500');
                textarea.classList.remove('border-rose-500/50', 'focus:border-rose-500', 'focus:ring-rose-500/50');
            }
        }

        window.copyResult = function() {
            const text = document.getElementById('resultText').innerText;
            navigator.clipboard.writeText(text).then(() => {
                const btn = event.currentTarget;
                const originalIcon = btn.innerHTML;
                btn.innerHTML = '<i class="fas fa-check text-green-400"></i>';
                setTimeout(() => btn.innerHTML = originalIcon, 2000);
            });
        };

        window.downloadResult = function() {
            const text = document.getElementById('resultText').innerText;
            const blob = new Blob([text], { type: 'text/plain' });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `AI_Result_${new Date().getTime()}.txt`;
            a.click();
            URL.revokeObjectURL(url);
        };

        function setPanelActive() {
            const panel = document.getElementById('resultPanel');
            panel.classList.remove('opacity-50', 'grayscale', 'pointer-events-none');
            panel.classList.add('ring-1', 'ring-indigo-500/30', 'shadow-[0_0_30px_rgba(99,102,241,0.1)]');
            document.getElementById('initialState').classList.add('hidden');
        }

        document.addEventListener('DOMContentLoaded', function () {
            const textarea = document.getElementById('textInput');
            const form = document.getElementById('aiForm');

            textarea.addEventListener('input', updateCharCount);
            textarea.addEventListener('paste', () => setTimeout(updateCharCount, 10));
            
            form.addEventListener('submit', async (e) => {
                e.preventDefault();
                
                const text = textarea.value.trim();
                const modeSelect = document.getElementById('modeSelect');
                const mode = modeSelect.value;
                const modeName = modeSelect.options[modeSelect.selectedIndex].text;
                const model = document.getElementById('modelSelect').value;

                if (!text) {
                    Swal.fire({
                        icon: 'error',
                        title: 'Oops...',
                        text: 'Teks tidak boleh kosong!',
                        background: '#1e293b', color: '#f1f5f9', confirmButtonColor: '#6366f1'
                    });
                    return;
                }
                
                if (text.length > MAX_INPUT_LENGTH) {
                    Swal.fire({
                        icon: 'warning',
                        title: 'Teks Terlalu Panjang',
                        text: `Batas maksimal adalah ${MAX_INPUT_LENGTH} karakter.`,
                        background: '#1e293b', color: '#f1f5f9', confirmButtonColor: '#6366f1'
                    });
                    return;
                }

                const minRequired = MIN_CHARS_RULES[mode] || 5; 
                if (text.length < minRequired) {
                    Swal.fire({
                        icon: 'warning',
                        title: 'Validasi Error',
                        html: `Fitur <b>${modeName}</b> membutuhkan teks informasi yang cukup.<br><br>Minimal butuh <b>${minRequired}</b> karakter.<br>Teks kamu hanya <b>${text.length}</b> karakter.`,
                        background: '#1e293b', color: '#f1f5f9', confirmButtonColor: '#10b981', confirmButtonText: 'OK, Paham'
                    });
                    return;
                }

                setPanelActive();
                document.getElementById('loading').classList.remove('hidden');
                document.getElementById('resultContent').classList.add('hidden');
                document.getElementById('outputActions').classList.replace('opacity-100', 'opacity-0');
                
                const btn = form.querySelector('button[type="submit"]');
                const originalBtnContent = btn.innerHTML;
                btn.innerHTML = '<i class="fas fa-circle-notch fa-spin"></i> Processing...';
                btn.disabled = true;
                btn.classList.add('opacity-70', 'cursor-not-allowed');

                try {
                    const res = await fetch('/ai', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ text, mode, model })
                    });

                    const data = await res.json();
                    
                    if (!res.ok || data.result.includes("API Error") || data.result.includes("Gagal")) {
                        throw new Error(data.result || `Server error: ${res.status}`);
                    }

                    document.getElementById('loading').classList.add('hidden');
                    document.getElementById('resultContent').classList.remove('hidden');
                    document.getElementById('outputActions').classList.replace('opacity-0', 'opacity-100');
                    
                    document.getElementById('resultText').innerHTML = data.result.replace(/\n/g, '<br>');
                    
                    addToHistory(data.result, mode, model, text);

                    if(window.innerWidth < 1024) {
                        document.getElementById('resultPanel').scrollIntoView({ behavior: 'smooth', block: 'start' });
                    }

                } catch (err) {
                    document.getElementById('loading').classList.add('hidden');
                    document.getElementById('resultContent').classList.remove('hidden');
                    document.getElementById('resultText').innerHTML = `
                        <div class="bg-rose-500/10 border border-rose-500/20 rounded-xl p-4 text-rose-400 text-sm flex gap-3">
                            <i class="fas fa-triangle-exclamation mt-0.5"></i>
                            <div>
                                <strong class="block mb-1 text-rose-300">Gagal memproses permintaan</strong>
                                ${err.message}
                            </div>
                        </div>`;
                } finally {
                    btn.innerHTML = originalBtnContent;
                    btn.disabled = false;
                    btn.classList.remove('opacity-70', 'cursor-not-allowed');
                }
            });

            renderHistory();
        });
    </script>
</body>
</html>
    '''

@app.route("/ai", methods=["POST"])
def ai():
    data = request.get_json()
    text = data.get("text", "").strip()
    mode = data.get("mode", "")
    model = data.get("model", "llama-3.1-8b-instant")

    if not text:
        return jsonify({"result": "Teks tidak boleh kosong!"})

    if len(text) > MAX_INPUT_LENGTH:
        parts = split_text(text)
        results = [query(build_prompt(mode, part), model) for part in parts]
        combined = "\n\n".join(results)
        result = refine_output(mode, combined)
    else:
        prompt = build_prompt(mode, text)
        result = query(prompt, model)

    return jsonify({"result": result})

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)