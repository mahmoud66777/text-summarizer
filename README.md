# Text Summarizer & Question Answering App

A Streamlit-based web application that provides intelligent text summarization and question-answering capabilities using state-of-the-art transformer models.

## Features

- 📝 **Text Summarization**: Automatically generate concise summaries of long texts
- ❓ **Question Answering**: Ask questions about your text and get accurate answers
- 📄 **Multiple Input Formats**: Support for plain text, .txt files, and PDF uploads
- 🧠 **Persistent Sessions**: Summaries stay visible while asking multiple questions
- 🎯 **Smart Chunking**: Intelligent text processing that preserves context
- 📊 **Confidence Scoring**: See how confident the model is in its answers
- 🔍 **Source Context**: View the exact text section used to generate answers

## Models Used

- **Summarization**: `sshleifer/distilbart-cnn-12-6` - Efficient CNN-based BART model
- **Question Answering**: `deepset/roberta-base-squad2` - High-accuracy RoBERTa model trained on SQuAD 2.0

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/text-summarizer-qa.git
   cd text-summarizer-qa
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv .venv
   ```

3. **Activate the virtual environment**:
   - Windows: `.\.venv\Scripts\Activate.ps1`
   - macOS/Linux: `source .venv/bin/activate`

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. **Start the application**:
   ```bash
   streamlit run app.py
   ```

2. **Open your browser** and navigate to `http://localhost:8503`

3. **Upload or paste your text**:
   - Paste text directly into the text area
   - Upload a .txt file
   - Upload a PDF file

4. **Get a summary**:
   - Click "Summarize" to generate an intelligent summary
   - The summary will persist while you ask questions

5. **Ask questions**:
   - Type your question in the input field
   - Click "Get Answer" to receive an AI-generated response
   - View confidence scores and source context

## Example Use Cases

- 📚 **Academic Research**: Summarize papers and ask specific questions
- 📰 **News Analysis**: Get quick summaries and query specific details
- 📖 **Document Review**: Process long documents and extract key information
- 🎓 **Study Aid**: Summarize textbooks and ask study questions

## Technical Details

### Text Processing
- Smart chunking algorithm that preserves sentence boundaries
- Configurable chunk sizes (default: 2000 characters)
- Context-aware splitting for better comprehension

### Answer Quality
- Minimum confidence thresholds to filter poor answers
- Multiple candidate evaluation for best answer selection
- Fallback responses for low-confidence scenarios

## Requirements

- Python 3.7+
- Streamlit
- Transformers (Hugging Face)
- PyTorch
- PyPDF2 (for PDF support)

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Hugging Face for providing excellent pre-trained models
- Streamlit for the amazing web app framework
- The open-source ML community for making this possible

## Support

If you encounter any issues or have questions, please open an issue on GitHub.
