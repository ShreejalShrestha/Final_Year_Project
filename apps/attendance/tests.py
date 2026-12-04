from django.test import TestCase
from django.utils import timezone

from apps.classes.models import ClassSession, CourseClass
from apps.students.models import Student

from .models import Attendance
from .services import attendance_percentage, mark_present_from_recognition, set_attendance_manually


class AttendanceDedupTests(TestCase):
    def setUp(self):
        self.student = Student.objects.create(
            student_id="T001", full_name="Test Student", consent_given=True
        )
        course = CourseClass.objects.create(name="Test Class")
        self.session = ClassSession.objects.create(
            course_class=course, status=ClassSession.Status.ACTIVE, started_at=timezone.now()
        )

    def test_first_recognition_creates_one_record(self):
        rec, created = mark_present_from_recognition(
            student_id=self.student.pk, session_id=self.session.pk, confidence=0.71
        )
        self.assertTrue(created)
        self.assertEqual(rec.status, Attendance.Status.PRESENT)
        self.assertEqual(rec.source, Attendance.Source.RECOGNITION)

    def test_repeated_recognition_does_not_duplicate(self):
        for _ in range(20):
            mark_present_from_recognition(
                student_id=self.student.pk, session_id=self.session.pk, confidence=0.6
            )
        self.assertEqual(
            Attendance.objects.filter(student=self.student, session=self.session).count(), 1
        )

    def test_manual_correction_marks_audit_fields(self):
        mark_present_from_recognition(
            student_id=self.student.pk, session_id=self.session.pk, confidence=0.6
        )
        rec = set_attendance_manually(
            student=self.student, session=self.session,
            status=Attendance.Status.ABSENT, user=None, note="wrong match",
        )
        self.assertTrue(rec.corrected)
        self.assertEqual(rec.status, Attendance.Status.ABSENT)
        self.assertEqual(rec.source, Attendance.Source.MANUAL)

    def test_attendance_percentage_uses_closed_sessions(self):
        self.session.close()
        mark_present_from_recognition(
            student_id=self.student.pk, session_id=self.session.pk, confidence=0.6
        )
        self.assertEqual(attendance_percentage(self.student), 100.0)

    def test_active_and_scheduled_records_do_not_inflate_rate(self):
        course = self.session.course_class
        completed = ClassSession.objects.create(
            course_class=course, status=ClassSession.Status.CLOSED
        )
        scheduled = ClassSession.objects.create(course_class=course)
        for session in (self.session, scheduled):
            Attendance.objects.create(
                student=self.student, session=session,
                status=Attendance.Status.PRESENT, marked_at=timezone.now(),
            )
        self.assertEqual(attendance_percentage(self.student), 0.0)
        Attendance.objects.create(
            student=self.student, session=completed,
            status=Attendance.Status.PRESENT, marked_at=timezone.now(),
        )
        self.assertEqual(attendance_percentage(self.student), 100.0)

    def test_percentage_respects_class_scope_and_absences(self):
        course = self.session.course_class
        other_course = CourseClass.objects.create(name="Other Class")
        for selected_course, status in (
            (course, Attendance.Status.PRESENT),
            (course, Attendance.Status.ABSENT),
            (other_course, Attendance.Status.PRESENT),
        ):
            session = ClassSession.objects.create(
                course_class=selected_course, status=ClassSession.Status.CLOSED
            )
            Attendance.objects.create(
                student=self.student, session=session, status=status,
                marked_at=timezone.now(),
            )
        self.assertEqual(attendance_percentage(self.student, course), 50.0)
        self.assertEqual(attendance_percentage(self.student, other_course), 100.0)
        self.assertEqual(attendance_percentage(self.student), 66.7)

    def test_no_closed_sessions_returns_zero(self):
        mark_present_from_recognition(
            student_id=self.student.pk, session_id=self.session.pk, confidence=0.6
        )
        self.assertEqual(attendance_percentage(self.student), 0.0)
