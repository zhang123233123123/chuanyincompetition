from typing import List, Optional

from pydantic import BaseModel, Field


class ResumeProfile(BaseModel):
    name: str = ""
    email: str = ""
    phone: str = ""
    summary: str = ""
    location: str = ""
    linkedin: Optional[str] = None
    website: Optional[str] = None
    avatar: Optional[str] = None


class ExperienceItem(BaseModel):
    id: str = ""
    company: str = ""
    role: str = ""
    startDate: str = ""
    endDate: str = ""
    description: str = ""
    highlights: List[str] = Field(default_factory=list)
    location: Optional[str] = None
    tags: Optional[List[str]] = None


class EducationItem(BaseModel):
    id: str = ""
    school: str = ""
    degree: str = ""
    year: str = ""


class ResumeData(BaseModel):
    language: str = "en"
    template: str = "modern"
    profile: ResumeProfile = Field(default_factory=ResumeProfile)
    education: List[EducationItem] = Field(default_factory=list)
    experience: List[ExperienceItem] = Field(default_factory=list)
    skills: List[str] = Field(default_factory=list)


class ParseRequest(BaseModel):
    text: str
    source_lang: Optional[str] = None
    target_lang: Optional[str] = None


class ParseResponse(BaseModel):
    data: ResumeData
    source_lang: str
    target_lang: str
    warnings: Optional[List[str]] = None


class TranslateRequest(BaseModel):
    text: str
    source_lang: Optional[str] = None
    target_lang: str


class TranslateResponse(BaseModel):
    text: str
