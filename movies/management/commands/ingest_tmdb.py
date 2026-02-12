"""
Management command to ingest popular movies from the TMDB API.

Usage:
    python manage.py ingest_tmdb

Requires the TMDB_API_KEY environment variable to be set with a valid
TMDB API *Read Access Token* (Bearer token).
"""

import os
from datetime import datetime

import requests
from django.core.management.base import BaseCommand, CommandError
from tqdm import tqdm

from movies.models import Genre, Movie

TMDB_BASE_URL = "https://api.themoviedb.org/3/movie/popular?language=en-US&page={}"
TOTAL_PAGES = 5


class Command(BaseCommand):
    help = "Fetch popular movies from TMDB and store them in the database."

    def handle(self, *args, **options):
        token = os.getenv("TMDB_API_KEY")
        if not token:
            raise CommandError(
                "TMDB_API_KEY environment variable is not set. "
                "Please export it before running this command."
            )

        headers = {
            "accept": "application/json",
            "Authorization": f"Bearer {token}",
        }

        self.stdout.write(self.style.NOTICE("Starting TMDB ingestion..."))

        movies_created = 0
        movies_updated = 0

        for page in tqdm(range(1, TOTAL_PAGES + 1), desc="Fetching pages"):
            url = TMDB_BASE_URL.format(page)

            try:
                response = requests.get(url, headers=headers, timeout=15)
                response.raise_for_status()
            except requests.exceptions.RequestException as exc:
                self.stderr.write(
                    self.style.ERROR(f"Failed to fetch page {page}: {exc}")
                )
                continue

            data = response.json()
            results = data.get("results", [])

            for item in results:
                # ----- Upsert genres -----
                genre_ids = item.get("genre_ids", [])
                # TMDB popular endpoint only returns genre IDs, not names.
                # We store them by ID; a separate genre-list fetch could
                # populate names later.  For now, create placeholders.
                for gid in genre_ids:
                    Genre.objects.get_or_create(
                        id=gid,
                        defaults={"name": f"Genre-{gid}"},
                    )

                # ----- Parse release date -----
                release_date = None
                raw_date = item.get("release_date")
                if raw_date:
                    try:
                        release_date = datetime.strptime(raw_date, "%Y-%m-%d").date()
                    except ValueError:
                        pass

                # ----- Upsert movie -----
                movie, created = Movie.objects.update_or_create(
                    tmdb_id=item["id"],
                    defaults={
                        "title": item.get("title", ""),
                        "overview": item.get("overview", ""),
                        "release_date": release_date,
                        "poster_path": item.get("poster_path", ""),
                        "vote_average": item.get("vote_average", 0.0),
                    },
                )
                movie.genres.set(genre_ids)

                if created:
                    movies_created += 1
                else:
                    movies_updated += 1

        # ----- Fetch genre names from TMDB genre list endpoint -----
        self._sync_genre_names(headers)

        self.stdout.write(
            self.style.SUCCESS(
                f"Done! Created {movies_created}, "
                f"updated {movies_updated} movies."
            )
        )

    # ------------------------------------------------------------------
    # Helper: populate Genre.name from the TMDB genre-list endpoint
    # ------------------------------------------------------------------
    @staticmethod
    def _sync_genre_names(headers: dict) -> None:
        """Fetch the official TMDB genre list and update stored names."""
        url = "https://api.themoviedb.org/3/genre/movie/list?language=en"
        try:
            resp = requests.get(url, headers=headers, timeout=15)
            resp.raise_for_status()
            for g in resp.json().get("genres", []):
                Genre.objects.filter(id=g["id"]).update(name=g["name"])
        except requests.exceptions.RequestException:
            pass  # non-critical; genre names can be updated later
