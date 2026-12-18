---
title: 'Projects'
date: 2025-05-15
type: landing

design:
  # Section spacing
  spacing: '5rem'

# Page sections
sections:
  - block: collection
    id: projects
    content:
      title: Research Projects
      count: 0
      filters:
        featured_only: true
        folders: [project]
    design:
      view: article-grid
      fill_image: false
      columns: 2
      css_class: projects-index
  - block: collection
    id: coursework
    content:
      title: Coursework
      count: 0
      filters:
        exclude_featured: true
        folders: [project]
    design:
      view: coursework
      css_class: projects-index
---
