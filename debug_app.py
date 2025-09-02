import traceback
import sys

try:
    print("Starting ASL Chat App...")
    from app import ASLChatApp
    
    print("App imported successfully, starting...")
    app = ASLChatApp()
    print("App created successfully, running...")
    app.run()
    
except Exception as e:
    print(f"Error occurred: {e}")
    print("Full traceback:")
    traceback.print_exc()
    input("Press Enter to exit...") 