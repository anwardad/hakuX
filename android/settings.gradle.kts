pluginManagement {
  repositories {
    google()
    // Google Cloud Storage mirror for Maven Central. Keep Maven Central below
    // as a fallback if an artifact has not reached the mirror yet.
    maven {
      name = "MavenCentralGcsMirror"
      url = uri("https://maven-central.storage-download.googleapis.com/maven2/")
    }
    gradlePluginPortal()
    mavenCentral()
  }
}
dependencyResolutionManagement {
  repositoriesMode.set(RepositoriesMode.FAIL_ON_PROJECT_REPOS)
  repositories {
    google()
    // Use the mirror first to avoid Maven Central HTTP 429 rate limits in CI.
    maven {
      name = "MavenCentralGcsMirror"
      url = uri("https://maven-central.storage-download.googleapis.com/maven2/")
    }
    mavenCentral()
  }
}
rootProject.name = "hakuX"
include(":app")
