import os
from flask import Flask, request, jsonify
from crewai import Agent, Task, Crew, Process, LLM
from crewai_tools import BaseTool
from typing import Dict, Any
import json
from datetime import datetime

# Initialize Flask app
app = Flask(__name__)

# Google API Key configuration
GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY', "AIzaSyAF8Ug10x3yo5-Y5uv2iVQDmq69yElnOXA")

class ResumeAnalyzerTool(BaseTool):
    name: str = "Resume Analyzer"
    description: str = "Analyzes input text and extracts relevant information for resume generation"
    
    def _run(self, text: str) -> str:
        """Extract and structure information from input text"""
        # This tool helps structure the input text for better processing
        return f"Analyzing the following information: {text}"

class ResumeFormatterTool(BaseTool):
    name: str = "Resume Formatter"
    description: str = "Formats the extracted information into the specified resume template"
    
    def _run(self, structured_data: str) -> str:
        """Format the data according to the resume template"""
        return f"Formatting resume with data: {structured_data}"

# Initialize Gemini LLM
gemini_llm = LLM(
    model="gemini/gemini-1.5-flash",  # Using Gemini 1.5 Flash (2.5 might not be available yet)
    api_key=GOOGLE_API_KEY,
    temperature=0.7,
    stop=["END"],
)

# Define the Resume Generator Agent
resume_agent = Agent(
    role='Professional Resume Writer',
    goal='Generate a professional resume based on provided information',
    backstory="""You are an expert resume writer with years of experience in creating 
    professional resumes for various industries. You understand how to structure 
    information effectively and present it in a clean, professional format that 
    matches the provided template style.""",
    verbose=True,
    allow_delegation=False,
    llm=gemini_llm,
    tools=[ResumeAnalyzerTool(), ResumeFormatterTool()]
)

def create_resume_task(input_text: str) -> Task:
    """Create a task for resume generation"""
    return Task(
        description=f"""
        Based on the following information: "{input_text}"
        
        Generate a professional resume following this exact format and structure:
        
        1. Header with Name, Title, Email, Phone, DOB
        2. Academic Profile (degrees, institutions, grades, years)
        3. Academic Achievements (competitions, awards, recognitions)
        4. Professional Experience (with months/years, company, role, domain, responsibilities, achievements)
        5. Internships (if applicable)
        6. Professional Qualifications & Certifications
        7. Projects (academic and professional)
        8. Position of Responsibility
        9. Extra Curricular Achievements & Activities
        10. Hobbies & Interests
        
        Use the same formatting style as the provided examples:
        - Clean section headers
        - Bullet points for responsibilities and achievements
        - Proper date formatting
        - Professional language and terminology
        - Organized layout with clear sections
        
        Extract all relevant information from the input text and organize it appropriately.
        If some sections don't have information, you may omit them or indicate "Not specified".
        
        Generate a complete, professional resume that matches the quality and format of the examples provided.
        """,
        agent=resume_agent,
        expected_output="A complete, professionally formatted resume text matching the provided template style"
    )

# Create the crew
def create_resume_crew(input_text: str):
    """Create a crew for resume generation"""
    task = create_resume_task(input_text)
    
    crew = Crew(
        agents=[resume_agent],
        tasks=[task],
        verbose=2,
        process=Process.sequential
    )
    
    return crew

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat()
    })

@app.route('/generate-resume', methods=['POST'])
def generate_resume():
    """Main endpoint for resume generation"""
    try:
        # Get input data
        data = request.get_json()
        
        if not data or 'input_text' not in data:
            return jsonify({
                'error': 'Missing input_text in request body'
            }), 400
        
        input_text = data['input_text']
        
        if not input_text.strip():
            return jsonify({
                'error': 'input_text cannot be empty'
            }), 400
        
        # Create and run the crew
        crew = create_resume_crew(input_text)
        result = crew.kickoff()
        
        # Return the generated resume
        return jsonify({
            'success': True,
            'resume': result,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({
            'error': f'An error occurred: {str(e)}',
            'success': False,
            'timestamp': datetime.now().isoformat()
        }), 500

@app.route('/generate-resume-formatted', methods=['POST'])
def generate_resume_formatted():
    """Enhanced endpoint with additional formatting options"""
    try:
        data = request.get_json()
        
        if not data or 'input_text' not in data:
            return jsonify({
                'error': 'Missing input_text in request body'
            }), 400
        
        input_text = data['input_text']
        template_style = data.get('template_style', 'professional')  # Future expansion
        include_photo = data.get('include_photo', False)  # Future expansion
        
        if not input_text.strip():
            return jsonify({
                'error': 'input_text cannot be empty'
            }), 400
        
        # Enhanced task creation with additional parameters
        enhanced_task = Task(
            description=f"""
            Based on the following information: "{input_text}"
            
            Generate a professional resume following the EXACT format shown in the examples.
            
            CRITICAL FORMATTING REQUIREMENTS:
            - Use the exact same section headers and structure
            - Maintain consistent bullet point formatting
            - Include all relevant sections based on available information
            - Use professional language and industry terminology
            - Format dates consistently (MMM YYYY format)
            - Organize content logically within each section
            
            SECTIONS TO INCLUDE (if information is available):
            1. Name and Contact Information (Email, Phone, DOB)
            2. Academic Profile (with GPA/percentage and years)
            3. Academic Achievements
            4. Professional Experience (with detailed roles & responsibilities)
            5. Internships
            6. Professional Qualifications & Certifications
            7. Projects (Academic and Professional)
            8. Position of Responsibility
            9. Extra Curricular Achievements & Activities
            10. Hobbies & Interests
            
            Extract information intelligently and format it professionally.
            Ensure the output matches the quality and structure of the provided examples.
            """,
            agent=resume_agent,
            expected_output="A professionally formatted resume matching the provided template exactly"
        )
        
        crew = Crew(
            agents=[resume_agent],
            tasks=[enhanced_task],
            verbose=2,
            process=Process.sequential
        )
        
        result = crew.kickoff()
        
        return jsonify({
            'success': True,
            'resume': result,
            'template_style': template_style,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({
            'error': f'An error occurred: {str(e)}',
            'success': False,
            'timestamp': datetime.now().isoformat()
        }), 500

# Configuration and environment setup
@app.before_first_request
def setup():
    """Setup function to check environment variables"""
    if not os.getenv('GOOGLE_API_KEY') and not GOOGLE_API_KEY:
        print("Warning: GOOGLE_API_KEY environment variable not set")

if __name__ == '__main__':
    # Set your Google API key if not already set in environment
    # os.environ['GOOGLE_API_KEY'] = 'your-google-api-key-here'
    
    app.run(debug=True, host='0.0.0.0', port=5000)
