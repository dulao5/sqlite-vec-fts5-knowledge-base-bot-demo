import MeCab
import sys

print("--- Starting MeCab Test ---")
try:
    print("Attempting to create MeCab.Tagger()...")
    tagger = MeCab.Tagger()
    print("✅ MeCab.Tagger() created successfully!" )

    text = "杉並区"
    node = tagger.parseToNode(text)
    print("Parsing a test node...")
    while node:
        print(f"surface: '{node.surface}', feature: '{node.feature}'")
        node = node.next
    print("--- Test Finished ---")

except Exception as e:
    print(f"❌ ERROR:  {e}")
    print(f"Python executable: {sys.executable}")
    print(f"Python version: {sys.version}")
    import os
    print(f"LD_LIBRARY_PATH: {os.environ.get('LD_LIBRARY_PATH', 'Not Set')}")
    print("--- Test Finished ---")