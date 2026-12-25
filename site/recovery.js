(() => {
 // Start frames of the four annotations in each 25 fps recording.
 const frames = {
   'classify-objects-2413': [0,27,80,98],
   'organize-table-955': [0,45,80,273],
   'general-pickup-065': [0,78,119,139],
   'fill-pen-holder-105': [0,16,43,72]
 }
 const playlist = clips.filter(([id]) => frames[id])
 const video = $('#retry-open video')
 const toggle = $('#retry-play')
 const choices = $('#retry-list')
 const rates = $('#retry-rate')
 const stages = $('#retry-stages')
 const description = $('#retry-description')
 let selected, starts, started = false, rate = 1

 function update() {
   const t = video.currentTime
   const stage = starts.filter(time => t + .001 >= time).length - 1
   Array.from(stages.children).forEach((button,i) => {
     button.setAttribute('aria-current',i === stage ? 'step' : 'false')
   })
 }
 function play() {
   started = true
   video.playbackRate = rate
   video.play().catch(() => {})
 }
 function select(clip) {
   const [id,,title,,detail] = clip
   selected = clip
   starts = frames[id].map(frame => frame / 25)
   video.poster = 'site/posters/' + id + '.jpg'
   video.src = 'assets/videos/' + id + '.mp4'
   video.setAttribute('aria-label',title)
   $('#retry-open').setAttribute('aria-label','Enlarge recovery video, ' + title)
   description.textContent = detail
   Array.from(choices.children).forEach((b,i) => b.setAttribute('aria-pressed',playlist[i] === clip))
   stages.replaceChildren(...['Approach','Miss','Retry','Lift'].map((label,i) => {
     const button = document.createElement('button')
     button.innerHTML = label + '<span>' + starts[i].toFixed(2) + 's</span>'
     button.onclick = () => { video.currentTime = starts[i]; play() }
     return button
   }))
   update()
 }
 for (const clip of playlist) {
   const [id,,title,duration] = clip
   const button = document.createElement('button')
   button.innerHTML = '<img loading="lazy" width="96" height="60" alt="" src="site/posters/' + id + '.jpg">' +
     '<span>' + title + '<small>' + (id === 'classify-objects-2413' ? 'Right' : 'Left') + ' wrist · ' + duration + '</small></span>'
   button.onclick = () => {
     if (selected !== clip) select(clip)
     else video.currentTime = 0
     play()
   }
   choices.append(button)
 }
 select(playlist[0])
 video.ontimeupdate = video.onseeked = update
 video.onplay = video.onpause = () => {
   toggle.setAttribute('aria-label',video.paused ? 'Play recovery' : 'Pause recovery')
   toggle.querySelector('use').setAttribute('href',video.paused ? '#play' : '#pause')
 }
 toggle.onclick = () => video.paused ? play() : video.pause()
 for (const b of rates.children) b.onclick = () => {
   rate = parseFloat(b.textContent)
   video.playbackRate = rate
   for (const other of rates.children) other.setAttribute('aria-pressed',b === other)
 }
 $('#retry-open').onclick = () => {
   video.pause()
   showClip(selected)
   player.currentTime = video.ended ? 0 : video.currentTime
   player.playbackRate = rate
 }
 new IntersectionObserver(([entry]) => {
   if (!entry.isIntersecting) video.pause()
   else if (!started && entry.intersectionRatio >= .65 && !dialog.open &&
            !document.hidden && !matchMedia('(prefers-reduced-motion: reduce)').matches) play()
 },{threshold:[0,.65]}).observe(video)
 document.addEventListener('visibilitychange',() => { if (document.hidden) video.pause() })
})()
