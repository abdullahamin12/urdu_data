with open('module4_utrnet_ocr.py', encoding='utf-8') as f:
    content = f.read()

old = 'UTRNET_PATH = os.path.join(os.path.dirname(__file__), "..", "End-To-End-Urdu-OCR-WebApp")'
new = r'UTRNET_PATH = r"C:\Users\dawood\Desktop\Urdu LLM Reasoning\End-To-End-Urdu-OCR-WebApp"'

if old in content:
    content = content.replace(old, new)
    with open('module4_utrnet_ocr.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print('Patched successfully')
else:
    print('String not found - showing current UTRNET_PATH line:')
    for line in content.split('\n'):
        if 'UTRNET_PATH' in line:
            print(repr(line))
