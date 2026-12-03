from google import genai
from config.settings import settings

client = genai.Client(api_key=settings.gemini_api_key)

try:
    response = client.models.generate_content(
        model=settings.gemini_model,
        contents="Reply with OK"
    )
    print("SUCCESS:", response.text)

except Exception as e:
    print("ERROR TYPE:", type(e).__name__)
    print("ERROR CODE:", getattr(e, "code", "N/A"))
    print("ERROR DETAILS:", str(e))