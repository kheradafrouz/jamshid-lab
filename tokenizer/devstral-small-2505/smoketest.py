from mistral_common.tokens.tokenizers.tekken import Tekkenizer
import statistics


class TekkenAdapter:

    def __init__(self, path):
        self.tokenizer = Tekkenizer.from_file(path)

    def __call__(self, text, add_special_tokens=False):

        token_ids = self.tokenizer.encode(
            text,
            bos=add_special_tokens,
            eos=add_special_tokens
        )

        return {
            "input_ids": token_ids
        }

    def decode(self, input_ids, skip_special_tokens=False):

        return self.tokenizer.decode(input_ids)


TOKENIZER_PATH = "./tokenizer_files/tekken.json"

tokenizer = TekkenAdapter(TOKENIZER_PATH)


# Dataset

datasets = {
    "Persian": [
        "سلام، من در حال ساخت یک مدل زبانی هستم.",
        "هوش مصنوعی آینده فناوری را تغییر می‌دهد.",
        "پردازش زبان طبیعی یکی از شاخه‌های هوش مصنوعی است.",
        "من می‌خواهم یک توکنایزر اختصاصی فارسی طراحی کنم.",
        "یادگیری ماشین به رایانه‌ها کمک می‌کند از داده‌ها الگو پیدا کنند.",
        "کتاب‌خواندن باعث افزایش دانش و تقویت قدرت تفکر می‌شود.",
        "امروزه بسیاری از کارهای روزمره با استفاده از اینترنت انجام می‌شوند.",
        "حفظ محیط زیست وظیفه مشترک همه انسان‌ها است.",
        "زبان فارسی دارای تاریخ و ادبیات بسیار غنی است.",
        "هدف این پروژه ساخت یک مدل چندزبانه با پشتیبانی قوی از فارسی است."
    ],

    "English": [
        "Hello, I am building a language model.",
        "Artificial intelligence is changing the future of technology.",
        "Natural language processing is a branch of artificial intelligence.",
        "I want to design a custom Persian tokenizer.",
        "Machine learning helps computers discover patterns in data.",
        "Reading books improves knowledge and critical thinking.",
        "Many everyday activities are now performed using the internet.",
        "Protecting the environment is a shared responsibility.",
        "Language is an important part of human culture.",
        "This project aims to build a multilingual model with strong Persian support."
    ],

    "Arabic": [
        "مرحباً، أنا أعمل على بناء نموذج لغوي.",
        "الذكاء الاصطناعي يغير مستقبل التكنولوجيا.",
        "معالجة اللغة الطبيعية من فروع الذكاء الاصطناعي.",
        "أريد تصميم أداة خاصة لتقسيم النصوص الفارسية.",
        "يساعد التعلم الآلي الحواسيب على اكتشاف الأنماط في البيانات.",
        "قراءة الكتب تزيد المعرفة وتنمي التفكير النقدي.",
        "أصبح الإنترنت جزءاً مهماً من حياتنا اليومية.",
        "حماية البيئة مسؤولية مشتركة بين جميع الناس.",
        "تتميز اللغة العربية بتاريخ طويل وأدب غني.",
        "يهدف هذا المشروع إلى تطوير نموذج متعدد اللغات يدعم اللغة الفارسية."
    ],

    "Turkish": [
        "Merhaba, bir dil modeli geliştiriyorum.",
        "Yapay zekâ teknolojinin geleceğini değiştiriyor.",
        "Doğal dil işleme, yapay zekânın önemli bir alanıdır.",
        "Farsça için özel bir tokenizer tasarlamak istiyorum.",
        "Makine öğrenmesi bilgisayarların verilerden örüntüler bulmasını sağlar.",
        "Kitap okumak bilgiyi artırır ve eleştirel düşünmeyi geliştirir.",
        "İnternet günlük hayatımızın önemli bir parçası hâline geldi.",
        "Çevreyi korumak herkesin ortak sorumluluğudur.",
        "Türkçe, kendine özgü sesleri ve dilbilgisi yapısıyla zengin bir dildir.",
        "Bu projenin amacı Farsçayı güçlü biçimde destekleyen çok dilli bir model geliştirmektir."
    ],

    "Chinese": [
        "你好，我正在开发一个语言模型。",
        "人工智能正在改变科技的未来。",
        "自然语言处理是人工智能的一个重要领域。",
        "我想为波斯语设计一个专用的分词器。",
        "机器学习帮助计算机从数据中发现规律。",
        "阅读书籍可以增加知识并提高思考能力。",
        "互联网已经成为现代生活的重要组成部分。",
        "保护环境是每个人共同的责任。",
        "语言是人类文化和交流的重要基础。",
        "这个项目旨在开发一个能够很好地支持波斯语的多语言模型。"
    ],

    "Russian": [
        "Здравствуйте, я разрабатываю языковую модель.",
        "Искусственный интеллект меняет будущее технологий.",
        "Обработка естественного языка является частью искусственного интеллекта.",
        "Я хочу создать специальный токенизатор для персидского языка.",
        "Машинное обучение помогает компьютерам находить закономерности в данных.",
        "Чтение книг расширяет знания и развивает мышление.",
        "Интернет стал важной частью повседневной жизни.",
        "Защита окружающей среды является общей ответственностью людей.",
        "Русский язык обладает богатой литературной традицией.",
        "Цель проекта — создать многоязычную модель с хорошей поддержкой персидского языка."
    ],

    "Spanish": [
        "Hola, estoy desarrollando un modelo de lenguaje.",
        "La inteligencia artificial está cambiando el futuro de la tecnología.",
        "El procesamiento del lenguaje natural es una rama de la inteligencia artificial.",
        "Quiero diseñar un tokenizador personalizado para el persa.",
        "El aprendizaje automático ayuda a las computadoras a encontrar patrones en los datos.",
        "Leer libros aumenta el conocimiento y mejora el pensamiento crítico.",
        "Internet se ha convertido en una parte importante de la vida cotidiana.",
        "Proteger el medio ambiente es una responsabilidad compartida.",
        "El español es una lengua hablada en muchos países del mundo.",
        "Este proyecto busca crear un modelo multilingüe con un buen soporte para el persa."
    ],

    "French": [
        "Bonjour, je développe actuellement un modèle de langage.",
        "L'intelligence artificielle transforme l'avenir de la technologie.",
        "Le traitement automatique du langage naturel est un domaine de l'intelligence artificielle.",
        "Je souhaite concevoir un tokenizer spécialisé pour le persan.",
        "L'apprentissage automatique aide les ordinateurs à découvrir des modèles dans les données.",
        "La lecture améliore les connaissances et développe l'esprit critique.",
        "Internet occupe une place importante dans notre vie quotidienne.",
        "La protection de l'environnement est une responsabilité collective.",
        "La langue française possède une longue tradition littéraire.",
        "Ce projet vise à créer un modèle multilingue offrant un excellent support du persan."
    ],

    "German": [
        "Hallo, ich entwickle gerade ein Sprachmodell.",
        "Künstliche Intelligenz verändert die Zukunft der Technologie.",
        "Die natürliche Sprachverarbeitung ist ein Bereich der künstlichen Intelligenz.",
        "Ich möchte einen speziellen Tokenizer für Persisch entwickeln.",
        "Maschinelles Lernen hilft Computern, Muster in Daten zu erkennen.",
        "Bücher zu lesen erweitert das Wissen und fördert kritisches Denken.",
        "Das Internet ist zu einem wichtigen Teil unseres Alltags geworden.",
        "Der Schutz der Umwelt ist eine gemeinsame Verantwortung.",
        "Die deutsche Sprache besitzt eine lange literarische Tradition.",
        "Dieses Projekt soll ein mehrsprachiges Modell mit starker Unterstützung für Persisch entwickeln."
    ],

    "Hindi": [
        "नमस्ते, मैं एक भाषा मॉडल विकसित कर रहा हूँ।",
        "कृत्रिम बुद्धिमत्ता तकनीक के भविष्य को बदल रही है।",
        "प्राकृतिक भाषा प्रसंस्करण कृत्रिम बुद्धिमत्ता की एक महत्वपूर्ण शाखा है।",
        "मैं फ़ारसी भाषा के लिए एक विशेष टोकनाइज़र बनाना चाहता हूँ।",
        "मशीन लर्निंग कंप्यूटर को डेटा में पैटर्न खोजने में मदद करती है।",
        "किताबें पढ़ने से ज्ञान बढ़ता है और सोचने की क्षमता विकसित होती है।",
        "इंटरनेट हमारे दैनिक जीवन का एक महत्वपूर्ण हिस्सा बन गया है।",
        "पर्यावरण की रक्षा करना हम सभी की साझा जिम्मेदारी है।",
        "हिंदी भारत की प्रमुख भाषाओं में से एक है।",
        "इस परियोजना का उद्देश्य फ़ारसी भाषा के अच्छे समर्थन के साथ एक बहुभाषी मॉडल बनाना है।"
    ]
}


# Tokenization Metrics

def calculate_metrics(sentences, tokenizer):

    token_counts = []
    word_counts = []
    char_counts = []

    for sentence in sentences:

        encoded = tokenizer(
            sentence,
            add_special_tokens=False
        )

        token_counts.append(len(encoded["input_ids"]))
        word_counts.append(len(sentence.split()))
        char_counts.append(len(sentence))

    total_tokens = sum(token_counts)
    total_words = sum(word_counts)
    total_chars = sum(char_counts)

    return {
        "total_tokens": total_tokens,
        "total_words": total_words,
        "total_chars": total_chars,
        "tokens_per_word": total_tokens / total_words,
        "tokens_per_character": total_tokens / total_chars,
        "avg_tokens_per_sentence": statistics.mean(token_counts)
    }


# Byte Efficiency & Round-Trip Validation

def calculate_byte_metrics(sentences, tokenizer):

    total_bytes = 0
    total_tokens = 0
    round_trip_passed = True

    for sentence in sentences:

        encoded = tokenizer(
            sentence,
            add_special_tokens=False
        )

        input_ids = encoded["input_ids"]

        total_bytes += len(sentence.encode("utf-8"))
        total_tokens += len(input_ids)

        decoded = tokenizer.decode(
            input_ids,
            skip_special_tokens=False
        )

        if decoded != sentence:
            round_trip_passed = False

            raise AssertionError(
                f"Round-trip failed: {sentence}"
            )

    return {
        "total_bytes": total_bytes,
        "total_tokens": total_tokens,
        "bytes_per_token": total_bytes / total_tokens,
        "tokens_per_1000_bytes": (
            total_tokens * 1000 / total_bytes
        ),
        "round_trip": round_trip_passed
    }


# Display Tokenization Results

def print_tokenization_results(language, metrics):

    print("\n" + "=" * 50)
    print(f"Language: {language}")
    print("-" * 50)

    print(f"Total Tokens: {metrics['total_tokens']}")
    print(f"Total Words: {metrics['total_words']}")

    print(
        f"Tokens / Word: "
        f"{metrics['tokens_per_word']:.3f}"
    )

    print(
        f"Tokens / Character: "
        f"{metrics['tokens_per_character']:.3f}"
    )

    print(
        f"Average Tokens / Sentence: "
        f"{metrics['avg_tokens_per_sentence']:.3f}"
    )


# Display Byte Efficiency Results

def print_byte_results(language, metrics):

    print("\n" + "-" * 50)
    print(f"Language: {language}")

    print(f"UTF-8 Bytes: {metrics['total_bytes']}")
    print(f"Tokens: {metrics['total_tokens']}")

    print(
        f"Bytes / Token: "
        f"{metrics['bytes_per_token']:.3f}"
    )

    print(
        f"Tokens / 1000 Bytes: "
        f"{metrics['tokens_per_1000_bytes']:.3f}"
    )

    status = "PASS" if metrics["round_trip"] else "FAIL"

    print(f"Round Trip: {status}")


# Main Execution

def main():

    print("\nTOKENIZER EVALUATION")
    print("=" * 50)

    for language, sentences in datasets.items():

        metrics = calculate_metrics(
            sentences,
            tokenizer
        )

        print_tokenization_results(
            language,
            metrics
        )

    print("\n\nBYTE EFFICIENCY EVALUATION")
    print("=" * 50)

    for language, sentences in datasets.items():

        metrics = calculate_byte_metrics(
            sentences,
            tokenizer
        )

        print_byte_results(
            language,
            metrics
        )

    print("\n" + "=" * 50)
    print("Evaluation Completed Successfully!")
    print("=" * 50)


# Run Program

if __name__ == "__main__":
    main()