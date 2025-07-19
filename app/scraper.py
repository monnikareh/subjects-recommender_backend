import requests
from bs4 import BeautifulSoup, Comment

URL = "https://www.fi.muni.cz/catalogue-current/?all=1"

def scrape_courses():
    response = requests.get(URL)
    response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")

    start = soup.find(string=lambda text: isinstance(text, Comment) and "BEGIN COURSES LIST" in text)
    end = soup.find(string=lambda text: isinstance(text, Comment) and "END COURSES LIST" in text)

    if not start or not end:
        print("Course list markers not found")
        return []

    courses = []
    # Collect all elements between start and end
    for elem in start.find_all_next():
        if elem == end:
            break
        if elem.name == "h3":
            code_tag = elem.find("a")
            if not code_tag:
                continue

            course_code = code_tag.text.strip()
            course_name = elem.get_text(separator=" ", strip=True).replace(course_code, "").strip()
            course_link = code_tag["href"]

            # Get tags (exam type, range, credits, semester)
            p_tag = elem.find_next_sibling("p")
            tags = [span.get_text(strip=True) for span in p_tag.find_all("span", class_="tag")] if p_tag else []

            # Get details (teachers, prerequisites, etc.)
            ul_tag = p_tag.find_next_sibling("ul") if p_tag else None
            details = {}
            if ul_tag:
                for li in ul_tag.find_all("li"):
                    strong = li.find("strong")
                    if strong:
                        key = strong.get_text(strip=True).replace(":", "")
                        value = li.get_text(separator=" ", strip=True).replace(strong.get_text(strip=True), "").strip()
                        comment_tag = li.find("em")
                        if comment_tag:
                            details[f"{key}_comment"] = comment_tag.get_text(strip=True)
                        details[key] = value
                    else:
                        details.setdefault("Teachers", []).append(li.get_text(strip=True))

            courses.append({
                "code": course_code,
                "name": course_name,
                "link": course_link,
                "tags": tags,
                "details": details
            })

    return courses


if __name__ == "__main__":
    data = scrape_courses()
    for course in data[:3]:
        print(course)