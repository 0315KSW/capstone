import json
import os

# 진행 상황을 저장할 파일
PROGRESS_FILE = "python_roadmap_progress.json"

# 로드맵 데이터
roadmap = {
    "1단계: 기초 준비 (1-2주)": [
        {
            "title": "파이썬 설치 및 환경 설정",
            "description": "Python 3.x 설치, VS Code 또는 PyCharm 설치",
            "tips": ["python.org에서 다운로드", "코드 에디터 설치"]
        },
        {
            "title": "첫 프로그램 작성하기",
            "description": "print('Hello World') 실행해보기",
            "tips": ["콘솔에서 파이썬 실행", "간단한 출력문 연습"]
        },
        {
            "title": "기본 개념 익히기",
            "description": "변수, 데이터 타입(숫자, 문자열, 불린)",
            "tips": ["변수 선언 연습", "기본 연산자 이해"]
        }
    ],
    "2단계: 기본 문법 (3-4주)": [
        {
            "title": "조건문 (if/else)",
            "description": "조건에 따라 다른 동작 수행하기",
            "tips": ["if, elif, else 문법", "비교 연산자 활용"]
        },
        {
            "title": "반복문 (for/while)",
            "description": "같은 작업을 여러 번 반복하기",
            "tips": ["for 루프", "while 루프", "range() 함수"]
        },
        {
            "title": "자료구조 기초",
            "description": "리스트, 딕셔너리, 튜플 다루기",
            "tips": ["리스트 생성 및 조작", "딕셔너리 활용법"]
        },
        {
            "title": "함수 만들기",
            "description": "재사용 가능한 코드 작성하기",
            "tips": ["def 키워드", "매개변수와 반환값"]
        }
    ],
    "3단계: 중급 개념 (4-6주)": [
        {
            "title": "모듈과 패키지",
            "description": "다른 사람의 코드 활용하기",
            "tips": ["import 문", "pip로 패키지 설치"]
        },
        {
            "title": "파일 다루기",
            "description": "텍스트 파일 읽기/쓰기",
            "tips": ["open(), read(), write()", "with 문 사용"]
        },
        {
            "title": "예외 처리",
            "description": "에러 상황 대비하기",
            "tips": ["try/except 문", "에러 타입 이해"]
        },
        {
            "title": "객체지향 기초",
            "description": "클래스와 객체 개념 이해",
            "tips": ["class 정의", "self 이해하기"]
        }
    ],
    "4단계: 실전 프로젝트 (진행 중)": [
        {
            "title": "간단한 계산기 만들기",
            "description": "사칙연산 기능 구현",
            "tips": ["함수 활용", "사용자 입력 처리"]
        },
        {
            "title": "TODO 리스트 앱",
            "description": "할 일 추가/삭제/저장 기능",
            "tips": ["리스트 조작", "파일 저장"]
        },
        {
            "title": "웹 스크래핑",
            "description": "웹사이트에서 데이터 수집",
            "tips": ["requests 라이브러리", "BeautifulSoup"]
        },
        {
            "title": "다음 단계 선택",
            "description": "관심 분야에 따라 특화 학습",
            "tips": ["웹 개발 (Django/Flask)", "데이터 분석 (Pandas)", "자동화 스크립트"]
        }
    ]
}


def load_progress():
    """진행 상황 불러오기"""
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}


def save_progress(progress):
    """진행 상황 저장하기"""
    with open(PROGRESS_FILE, 'w', encoding='utf-8') as f:
        json.dump(progress, f, ensure_ascii=False, indent=2)


def calculate_progress(progress):
    """전체 진행률 계산"""
    total = sum(len(steps) for steps in roadmap.values())
    completed = sum(progress.values())
    return int((completed / total) * 100)


def clear_screen():
    """화면 지우기"""
    os.system('cls' if os.name == 'nt' else 'clear')


def show_roadmap(progress):
    """로드맵 출력"""
    clear_screen()
    print("=" * 60)
    print("🐍 파이썬 학습 로드맵 (코딩 완전 초보자용)")
    print("=" * 60)
    print(f"\n📊 전체 진행률: {calculate_progress(progress)}%")
    print("=" * 60)
    print()
    
    step_number = 1
    for phase, steps in roadmap.items():
        print(f"\n{'='*60}")
        print(f"📚 {phase}")
        print('='*60)
        
        for step in steps:
            status = "✅" if progress.get(step_number, False) else "⭕"
            print(f"\n{status} {step_number}. {step['title']}")
            print(f"   설명: {step['description']}")
            print(f"   학습 포인트:")
            for tip in step['tips']:
                print(f"      • {tip}")
            step_number += 1
    
    print("\n" + "=" * 60)


def show_menu():
    """메뉴 출력"""
    print("\n📋 메뉴:")
    print("1. 단계 완료 표시하기")
    print("2. 단계 완료 취소하기")
    print("3. 전체 진행 상황 초기화")
    print("4. 학습 팁 보기")
    print("5. 종료")
    print()


def show_tips():
    """학습 팁 보기"""
    clear_screen()
    print("=" * 60)
    print("💡 파이썬 학습 팁")
    print("=" * 60)
    print()
    print("✨ 하루 30분~1시간씩 꾸준히 연습하는 것이 중요해요")
    print("✨ 각 개념을 배운 후 반드시 직접 코드를 작성해보세요")
    print("✨ 에러가 나면 좌절하지 말고 검색해보세요")
    print("   (구글에 영어로 검색하면 답이 많아요)")
    print("✨ 무료 학습 자료:")
    print("   • 점프 투 파이썬 (wikidocs.net)")
    print("   • 생활코딩")
    print("   • 코드잇")
    print("   • 프로그래머스")
    print()
    input("엔터를 누르면 메인 화면으로 돌아갑니다...")


def main():
    """메인 프로그램"""
    progress = load_progress()
    
    while True:
        show_roadmap(progress)
        show_menu()
        
        choice = input("선택 (1-5): ").strip()
        
        if choice == '1':
            try:
                step_num = int(input("완료한 단계 번호를 입력하세요: "))
                total_steps = sum(len(steps) for steps in roadmap.values())
                if 1 <= step_num <= total_steps:
                    progress[step_num] = True
                    save_progress(progress)
                    print(f"✅ {step_num}번 단계를 완료했습니다!")
                else:
                    print("❌ 잘못된 단계 번호입니다.")
            except ValueError:
                print("❌ 숫자를 입력해주세요.")
            input("\n엔터를 누르면 계속합니다...")
            
        elif choice == '2':
            try:
                step_num = int(input("취소할 단계 번호를 입력하세요: "))
                if step_num in progress:
                    progress[step_num] = False
                    save_progress(progress)
                    print(f"⭕ {step_num}번 단계를 미완료로 변경했습니다!")
                else:
                    print("❌ 해당 단계는 완료되지 않았습니다.")
            except ValueError:
                print("❌ 숫자를 입력해주세요.")
            input("\n엔터를 누르면 계속합니다...")
            
        elif choice == '3':
            confirm = input("정말 초기화하시겠습니까? (y/n): ").strip().lower()
            if confirm == 'y':
                progress = {}
                save_progress(progress)
                print("🔄 진행 상황이 초기화되었습니다!")
                input("\n엔터를 누르면 계속합니다...")
            
        elif choice == '4':
            show_tips()
            
        elif choice == '5':
            print("\n👋 파이썬 공부 화이팅!")
            break
            
        else:
            print("❌ 1-5 중에서 선택해주세요.")
            input("\n엔터를 누르면 계속합니다...")


if __name__ == "__main__":
    main()
    