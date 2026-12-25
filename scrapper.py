import requests
from bs4 import BeautifulSoup
import re

url = "https://www.fctraining.org/fc-data-science-machine-learning-ai-course.php"

text_data = ""

response = requests.get(url)
soup = BeautifulSoup(response.text, "html.parser")
text = soup.get_text()
text = re.sub(r"\[.*?\]", "", text)  # Remove schema tags
text = text.strip()

text_data += text + "\n\n"

with open("text.txt", "w", encoding="utf-8") as file:
    file.write(text_data)
