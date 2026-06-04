"""
Flask Web Application for Text Summarization System
BAHRIA UNIVERSITY - CSC 441 Natural Language Processing
"""

from flask import Flask, render_template, request, jsonify, send_file
import sys
import os
import time
import io
import json
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.summarizer import ExtractiveSummarizer, AbstractiveSummarizer
from src.evaluator import RougeEvaluator

app = Flask(__name__)
app.secret_key = 'summarization_secret_key_2026'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

extractive_summarizer = ExtractiveSummarizer()
abstractive_summarizer = AbstractiveSummarizer()
evaluator = RougeEvaluator()

UPLOAD_FOLDER = 'uploads'
HISTORY_FILE = 'history.json'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []

def save_history(history):
    with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
        json.dump(history[-20:], f, ensure_ascii=False, indent=2)

SAMPLE_TEXTS = {
    'news': '''Pakistan and China have signed several new economic cooperation agreements, further strengthening their strategic partnership. The signing ceremony in Islamabad saw representatives sign agreements worth over 5 billion dollars, covering energy, infrastructure, and information technology sectors. Prime Minister Shehbaz Sharif stated that these agreements will bring numerous job opportunities to Pakistan and promote economic development. The Chinese Ambassador emphasized that the China-Pakistan Economic Corridor remains an important part of the Belt and Road Initiative and will continue to promote regional connectivity. Experts believe these new agreements will further deepen the all-weather strategic partnership between the two countries. Under the agreements, Chinese companies will build three solar power stations in Pakistan with total capacity of 1000 megawatts. Additionally, both sides agreed to establish a new information technology park in Karachi to nurture local tech talent. The Pakistani Finance Minister said these investments will help Pakistan overcome current economic challenges. However, analysts warn that energy costs and political stability remain important factors for successful implementation of these projects.''',
    
    'report': '''Artificial Intelligence technology is rapidly transforming how various industries operate. In healthcare, AI is being used for disease diagnosis with accuracy rates exceeding 90 percent. The technology can analyze medical images and detect abnormalities faster than human radiologists. In finance, algorithmic trading systems process millions of transactions per second, optimizing investment strategies. Major banks are implementing AI chatbots to handle customer service inquiries. The education sector is developing personalized learning systems that adapt to individual student needs. These systems provide customized content based on each student's learning pace and style. Experts predict that AI will contribute 15.7 trillion dollars to the global economy by 2030. However, concerns about job displacement and ethical use of AI remain significant challenges. Researchers emphasize the need for proper regulation and guidelines for AI deployment. Many countries are now developing national AI strategies to address these concerns while maximizing the benefits of this transformative technology.''',

    'climate': '''Climate change is the most pressing challenge facing humanity today. Global temperatures have risen by 1.1 degrees Celsius since pre-industrial times. The last decade was the hottest on record according to NASA and NOAA scientists. Rising temperatures are causing polar ice caps to melt at unprecedented rates. Sea levels have increased by 8 inches over the past century, threatening coastal cities worldwide. Extreme weather events like hurricanes, floods, and wildfires are becoming more frequent and severe. Many species are at risk of extinction due to habitat loss from changing climate patterns. The Paris Agreement, signed by 195 countries, aims to limit warming to 1.5 degrees Celsius. Renewable energy sources like solar and wind power are key solutions to reduce carbon emissions. Scientists warn that immediate action is needed to avoid catastrophic consequences by 2050.'''
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/get_nlp_techniques')
def get_nlp_techniques():
    techniques = {
        'tokenization': 'Breaking text into individual words or tokens. This is the first step in text processing.',
        'stopword_removal': 'Removing common words like "the", "and", "is" that don\'t carry meaningful information.',
        'tfidf': 'Term Frequency-Inverse Document Frequency. Measures how important a word is in a document.',
        'cosine_similarity': 'Measures similarity between two sentences by calculating the cosine of the angle between them.',
        'sentence_ranking': 'Scoring and ranking sentences based on importance using TF-IDF weights and position bonuses.',
        'rouge_evaluation': 'Recall-Oriented Understudy for Gisting Evaluation. Standard metric for summary quality.'
    }
    return jsonify(techniques)

@app.route('/summarize', methods=['POST'])
def summarize():
    try:
        data = request.get_json()
        text = data.get('text', '')
        mode = data.get('mode', 'extractive')
        preset = data.get('preset', 'medium')
        language = data.get('language', 'english')
        
        if preset == 'short':
            ratio = 0.15
        elif preset == 'detailed':
            ratio = 0.45
        else:
            ratio = 0.30
        
        if not text or len(text.strip()) < 50:
            return jsonify({
                'success': False,
                'error': 'Text is too short. Please enter at least 50 characters.'
            })
        
        start_time = time.time()
        
        if mode == 'extractive':
            summary = extractive_summarizer.summarize(text, ratio=ratio)
            keywords = extractive_summarizer.extract_keywords(text, top_k=10)
            important_words = extractive_summarizer.get_important_words_with_scores(text, top_k=15)
        else:
            summary = abstractive_summarizer.summarize(text, ratio=ratio)
            keywords = extractive_summarizer.extract_keywords(text, top_k=10)
            important_words = extractive_summarizer.get_important_words_with_scores(text, top_k=15)
        
        elapsed_time = time.time() - start_time
        
        original_words = len(text.split())
        summary_words = len(summary.split())
        compression = (1 - summary_words / original_words) * 100 if original_words > 0 else 0
        
        # Save to history
        history = load_history()
        history.append({
            'id': len(history),
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'original_preview': text[:100] + '...' if len(text) > 100 else text,
            'summary_preview': summary[:100] + '...' if len(summary) > 100 else summary,
            'mode': mode,
            'compression': round(compression, 1),
            'original_words': original_words,
            'summary_words': summary_words
        })
        save_history(history)
        
        return jsonify({
            'success': True,
            'summary': summary,
            'keywords': keywords,
            'important_words': important_words,
            'original_length': len(text),
            'summary_length': len(summary),
            'original_words': original_words,
            'summary_words': summary_words,
            'compression': round(compression, 1),
            'processing_time': round(elapsed_time, 3),
            'mode_used': mode,
            'preset_used': preset,
            'ratio_used': round(ratio * 100)
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/upload', methods=['POST'])
def upload_file():
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file uploaded'})
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'})
        
        filename = file.filename
        ext = filename.rsplit('.', 1)[-1].lower()
        
        text = ""
        
        if ext == 'txt':
            text = file.read().decode('utf-8')
        
        elif ext == 'pdf':
            try:
                from PyPDF2 import PdfReader
                pdf_reader = PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text()
            except ImportError:
                return jsonify({'success': False, 'error': 'PyPDF2 not installed'})
        
        elif ext == 'docx':
            try:
                import docx
                doc = docx.Document(file)
                for para in doc.paragraphs:
                    text += para.text + '\n'
            except ImportError:
                return jsonify({'success': False, 'error': 'python-docx not installed'})
        
        else:
            return jsonify({'success': False, 'error': 'Unsupported file type. Use .txt, .pdf, or .docx'})
        
        if not text or len(text.strip()) < 50:
            return jsonify({'success': False, 'error': 'File contains insufficient text. Minimum 50 characters required.'})
        
        return jsonify({
            'success': True,
            'text': text,
            'filename': filename,
            'length': len(text)
        })
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/download', methods=['POST'])
def download_summary():
    try:
        data = request.get_json()
        summary = data.get('summary', '')
        filename = data.get('filename', 'summary.txt')
        
        if not filename.endswith('.txt'):
            filename += '.txt'
        
        file_data = io.BytesIO()
        file_data.write(summary.encode('utf-8'))
        file_data.seek(0)
        
        return send_file(
            file_data,
            as_attachment=True,
            download_name=filename,
            mimetype='text/plain'
        )
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/evaluate', methods=['POST'])
def evaluate():
    try:
        data = request.get_json()
        candidate = data.get('candidate', '')
        reference = data.get('reference', '')
        
        if not candidate or not reference:
            return jsonify({
                'success': False,
                'error': 'Both candidate and reference summaries are required.'
            })
        
        scores = evaluator.evaluate_all(candidate, reference)
        
        return jsonify({
            'success': True,
            'rouge_1_f1': scores['rouge-1']['f1'],
            'rouge_2_f1': scores['rouge-2']['f1'],
            'rouge_l_f1': scores['rouge-l']['f1'],
            'rouge_1_precision': scores['rouge-1']['precision'],
            'rouge_1_recall': scores['rouge-1']['recall']
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })

@app.route('/history', methods=['GET'])
def get_history():
    history = load_history()
    return jsonify({'success': True, 'history': history})

@app.route('/clear_history', methods=['POST'])
def clear_history():
    save_history([])
    return jsonify({'success': True})

@app.route('/sample/<sample_type>')
def get_sample(sample_type):
    if sample_type in SAMPLE_TEXTS:
        return jsonify({
            'success': True,
            'text': SAMPLE_TEXTS[sample_type]
        })
    else:
        return jsonify({
            'success': False,
            'error': 'Sample not found'
        })

if __name__ == '__main__':
    print("\n" + "="*50)
    print("TEXT SUMMARIZATION SYSTEM")
    print("="*50)
    print("\nFeatures Available:")
    print("  - Extractive Summarization (TF-IDF based)")
    print("  - Abstractive Summarization")
    print("  - Summary Length Presets: Short / Medium / Detailed")
    print("  - Keyword Highlighting")
    print("  - Pie Chart Visualization")
    print("  - Dark/Light Mode Toggle")
    print("  - History Section")
    print("  - NLP Techniques Information")
    print("  - File Upload (.txt, .pdf, .docx)")
    print("  - ROUGE Evaluation")
    print("\nServer starting at: http://localhost:5000")
    print("Press CTRL+C to stop the server\n")
    app.run(debug=True, host='0.0.0.0', port=5000)