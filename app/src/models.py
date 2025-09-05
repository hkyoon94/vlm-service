from fastapi import Form
from pydantic import BaseModel


class GenerateForm(BaseModel):
    job_id: str
    prompt: str

    @classmethod
    def from_form(cls, job_id: str = Form(...), prompt: str = Form(...)):
        return cls(job_id=job_id, prompt=prompt)


class CancelRequest(BaseModel):
    job_id: str


class CancelResponse(BaseModel):
    status: str
